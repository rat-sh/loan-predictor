"""Leak-free ML training, cross-validation, calibration, and benchmarking pipeline."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import io
import json
import logging
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from loansathi_ml.config import (
    ARTIFACTS_DIR,
    CATEGORICAL_COLS,
    DATA_ZIP_PATH,
    DROP_COLS,
    RAW_FEATURE_COLS,
    TARGET_COL,
    classify_bank_category,
)
from loansathi_ml.features import ALL_NUMERIC_COLS, DomainFeatureEngineer

logger = logging.getLogger(__name__)


def build_preprocessor(cat_cols: list[str] | None = None, num_cols: list[str] | None = None) -> ColumnTransformer:
    """Create leak-free preprocessing ColumnTransformer."""
    categorical = cat_cols if cat_cols is not None else CATEGORICAL_COLS
    numeric = num_cols if num_cols is not None else ALL_NUMERIC_COLS

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric),
            ("cat", categorical_pipe, categorical),
        ],
        verbose_feature_names_out=True,
    )


def build_candidate_pipelines(cat_cols: list[str] | None = None, num_cols: list[str] | None = None) -> dict[str, Pipeline]:
    """Return candidate sklearn Pipelines for fair model selection."""
    candidates: dict[str, Any] = {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            C=1.0,
            class_weight="balanced",
            random_state=42,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=80,
            max_depth=10,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=1,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=120,
            max_depth=5,
            learning_rate=0.06,
            min_samples_leaf=20,
            random_state=42,
        ),
    }
    return {
        name: Pipeline(
            steps=[
                ("engineer", DomainFeatureEngineer()),
                ("prep", build_preprocessor(cat_cols=cat_cols, num_cols=num_cols)),
                ("clf", clf),
            ]
        )
        for name, clf in candidates.items()
    }


def _encode_target(y_series: pd.Series) -> np.ndarray:
    arr = (
        y_series.astype(str)
        .str.strip()
        .str.upper()
        .isin(["Y", "YES", "APPROVED", "1"])
        .astype(int)
        .to_numpy()
    )
    return np.asarray(arr, dtype=int)


def _parse_summary_df(summary_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    for _, row in summary_df.iterrows():
        bank_id = str(row["Bank"]).strip()
        identity = str(row.get("Identity", "")).strip()
        loan_types = [t.strip() for t in str(row.get("Natural_LoanTypes", "")).split(",") if t.strip()]
        rate_str = str(row.get("Approval_Rate", "0")).replace("%", "").strip()
        try:
            approval_rate = round(float(rate_str) / 100.0, 4)
        except ValueError:
            approval_rate = 0.0

        meta[bank_id] = {
            "bank_id": bank_id,
            "display_name": bank_id.replace("_", " "),
            "category": classify_bank_category(bank_id, identity),
            "identity": identity,
            "supported_loan_types": loan_types,
            "rows": int(row.get("Rows", 0)),
            "historical_approval_rate": approval_rate,
            "is_retail": "no retail" not in identity.lower(),
        }
    return meta


def _compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "log_loss": round(float(log_loss(y_true, y_prob, labels=[0, 1])), 4),
    }


def _compute_fairness_slice(X_test: pd.DataFrame, y_pred: np.ndarray) -> dict[str, float]:
    """Compute approval-rate parity gap by Gender on held-out test split."""
    if "Gender" not in X_test.columns:
        return {}
    genders = X_test["Gender"].astype(str).str.strip()
    male_mask = genders == "Male"
    female_mask = genders == "Female"
    male_rate = float(y_pred[male_mask].mean()) if male_mask.any() else 0.0
    female_rate = float(y_pred[female_mask].mean()) if female_mask.any() else 0.0
    return {
        "male_predicted_approval_rate": round(male_rate, 4),
        "female_predicted_approval_rate": round(female_rate, 4),
        "gender_parity_gap": round(abs(male_rate - female_rate), 4),
    }


def train_single_bank(
    bank_id: str,
    df: pd.DataFrame,
    meta: dict[str, Any],
    cv_folds: int = 5,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train, cross-validate, calibrate, and evaluate one bank's pipeline."""
    clean = df.drop(columns=[c for c in DROP_COLS if c in df.columns]).copy()
    X = clean[RAW_FEATURE_COLS].copy()
    y = _encode_target(clean[TARGET_COL])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    candidates = build_candidate_pipelines()
    cv_scores: dict[str, float] = {}

    for name, pipe in candidates.items():
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
        cv_scores[name] = round(float(np.mean(scores)), 4)

    best_family = max(cv_scores, key=lambda k: cv_scores[k])

    # Fit uncalibrated pipeline on X_train for fast SHAP tree/linear explanations
    explain_pipeline = build_candidate_pipelines()[best_family]
    explain_pipeline.fit(X_train, y_train)

    # Calibrate probabilities via 3-fold Platt scaling (sigmoid) on X_train
    calibrated_model = CalibratedClassifierCV(
        estimator=build_candidate_pipelines()[best_family],
        method="sigmoid",
        cv=3,
    )
    calibrated_model.fit(X_train, y_train)

    y_prob = calibrated_model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    test_metrics = _compute_metrics(y_test, y_prob, y_pred)
    fairness = _compute_fairness_slice(X_test, y_pred)

    bundle = {
        "bank_id": bank_id,
        "display_name": meta.get("display_name", bank_id.replace("_", " ")),
        "model_family": best_family,
        "calibrated_model": calibrated_model,
        "explain_pipeline": explain_pipeline,
        "metrics": test_metrics,
        "cv_roc_auc": cv_scores,
        "fairness": fairness,
        "positive_rate_train": round(float(y_train.mean()), 4),
    }

    report_row = {
        "bank_id": bank_id,
        "display_name": bundle["display_name"],
        "category": meta.get("category", "private"),
        "model_family": best_family,
        "cv_roc_auc": cv_scores[best_family],
        **test_metrics,
        **fairness,
    }
    return bundle, report_row


def train_unified_benchmark(
    bank_frames: list[tuple[str, pd.DataFrame]],
    bank_meta: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Train & evaluate a unified multi-bank model as an architectural benchmark."""
    frames: list[pd.DataFrame] = []
    for bank_id, df in bank_frames:
        part = df.drop(columns=[c for c in DROP_COLS if c in df.columns]).copy()
        meta = bank_meta.get(bank_id, {})
        part["Bank_Category"] = meta.get("category", "private")
        part["Bank_Historical_Rate"] = float(meta.get("historical_approval_rate", 0.65))
        frames.append(part)

    full_df = pd.concat(frames, ignore_index=True)
    cat_cols = CATEGORICAL_COLS + ["Bank_Category"]
    num_cols = ALL_NUMERIC_COLS + ["Bank_Historical_Rate"]

    X = full_df[RAW_FEATURE_COLS + ["Bank_Category", "Bank_Historical_Rate"]].copy()
    y = _encode_target(full_df[TARGET_COL])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    pipe = Pipeline(
        steps=[
            ("engineer", DomainFeatureEngineer()),
            ("prep", build_preprocessor(cat_cols=cat_cols, num_cols=num_cols)),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_iter=150,
                    max_depth=6,
                    learning_rate=0.06,
                    random_state=42,
                ),
            ),
        ]
    )
    pipe.fit(X_train, y_train)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "description": "Unified HistGradientBoosting across pooled 57k rows with bank metadata",
        **_compute_metrics(y_test, y_prob, y_pred),
    }


def _train_and_save_worker(
    args: tuple[str, pd.DataFrame, dict[str, Any], Path, int],
) -> tuple[str, dict[str, Any]]:
    bank_id, df, meta, models_dir, cv_folds = args
    bundle, report_row = train_single_bank(bank_id, df, meta, cv_folds=cv_folds)
    model_path = models_dir / f"{bank_id}.joblib"
    joblib.dump(bundle, model_path, compress=3)
    return bundle["model_family"], report_row


def run_training(
    zip_path: Path = DATA_ZIP_PATH,
    artifacts_dir: Path = ARTIFACTS_DIR,
    cv_folds: int = 5,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Execute full leak-free multi-bank training and write versioned artifacts."""
    start_time = time.perf_counter()
    models_dir = artifacts_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    bank_frames: list[tuple[str, pd.DataFrame]] = []
    bank_meta: dict[str, dict[str, Any]] = {}

    with zipfile.ZipFile(zip_path, "r") as zf:
        for entry in sorted(zf.namelist()):
            if not entry.endswith(".csv"):
                continue
            name = Path(entry).name
            if "SUMMARY" in name.upper():
                summary_df = pd.read_csv(io.BytesIO(zf.read(entry)))
                bank_meta = _parse_summary_df(summary_df)
            else:
                bank_id = Path(entry).stem
                df = pd.read_csv(io.BytesIO(zf.read(entry)))
                bank_frames.append((bank_id, df))

    def default_meta(bid: str, df: pd.DataFrame) -> dict[str, Any]:
        return {
            "bank_id": bid,
            "display_name": bid.replace("_", " "),
            "category": "private",
            "identity": "",
            "supported_loan_types": [],
            "rows": len(df),
            "historical_approval_rate": 0.5,
            "is_retail": True,
        }

    tasks = [
        (bank_id, df, bank_meta.get(bank_id, default_meta(bank_id, df)), models_dir, cv_folds)
        for bank_id, df in bank_frames
    ]

    report_rows: list[dict[str, Any]] = []
    model_family_counts: dict[str, int] = {}

    def record_result(fam: str, report_row: dict[str, Any]) -> None:
        report_rows.append(report_row)
        model_family_counts[fam] = model_family_counts.get(fam, 0) + 1
        logger.info(
            "Trained %-28s | %s | ROC-AUC=%.3f | F1=%.3f | Brier=%.3f",
            report_row["bank_id"],
            fam,
            report_row["roc_auc"],
            report_row["f1_macro"],
            report_row["brier_score"],
        )

    if max_workers > 1:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_train_and_save_worker, task) for task in tasks]
            for fut in as_completed(futures):
                record_result(*fut.result())
    else:
        for task in tasks:
            record_result(*_train_and_save_worker(task))

    report_rows.sort(key=lambda r: r["bank_id"])

    unified_metrics = train_unified_benchmark(bank_frames, bank_meta)
    report_df = pd.DataFrame(report_rows)

    summary = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "training_duration_sec": round(time.perf_counter() - start_time, 2),
        "banks_trained": len(report_rows),
        "model_family_winners": model_family_counts,
        "aggregate_per_bank_metrics": {
            "mean_roc_auc": round(float(report_df["roc_auc"].mean()), 4),
            "mean_pr_auc": round(float(report_df["pr_auc"].mean()), 4),
            "mean_f1_macro": round(float(report_df["f1_macro"].mean()), 4),
            "mean_accuracy": round(float(report_df["accuracy"].mean()), 4),
            "mean_brier_score": round(float(report_df["brier_score"].mean()), 4),
            "mean_gender_parity_gap": round(float(report_df["gender_parity_gap"].mean()), 4),
        },
        "unified_pooled_benchmark": unified_metrics,
        "per_bank_metrics": report_rows,
    }

    (artifacts_dir / "bank_metadata.json").write_text(
        json.dumps(bank_meta, indent=2), encoding="utf-8"
    )
    (artifacts_dir / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    manifest = {
        "schema_version": "2.0.0",
        "generated_at_utc": summary["generated_at_utc"],
        "models_dir": "models",
        "bank_count": len(report_rows),
        "raw_features": RAW_FEATURE_COLS,
    }
    (artifacts_dir / "model_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Train LoanSathi calibrated multi-bank models.")
    parser.add_argument("--zip-path", type=Path, default=DATA_ZIP_PATH)
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    summary = run_training(
        zip_path=args.zip_path,
        artifacts_dir=args.artifacts_dir,
        cv_folds=args.cv_folds,
        max_workers=args.workers,
    )
    agg = summary["aggregate_per_bank_metrics"]
    print(
        f"\nTrained {summary['banks_trained']} banks in {summary['training_duration_sec']}s | "
        f"Mean ROC-AUC={agg['mean_roc_auc']:.4f} | Mean F1-Macro={agg['mean_f1_macro']:.4f} | "
        f"Mean Brier={agg['mean_brier_score']:.4f}"
    )


if __name__ == "__main__":
    main()
