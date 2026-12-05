"""Tests for leak-free ML training, SHAP explanation, and counterfactual advice."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from loansathi_ml.config import LoanApplicationInput
from loansathi_ml.explain import explain_prediction
from loansathi_ml.registry import ModelRegistry
from loansathi_ml.train import train_single_bank


def _make_synthetic_bank_df(n: int = 180, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    credit = rng.choice([1.0, 0.0], size=n, p=[0.75, 0.25])
    app_inc = rng.integers(20_000, 120_000, size=n).astype(float)
    co_inc = rng.choice([0.0, 20_000.0], size=n)
    loan_amt = rng.integers(80, 2000, size=n).astype(float)
    term = rng.choice([180.0, 240.0, 360.0], size=n)
    purpose = rng.choice(["Home", "Personal", "Vehicle"], size=n)

    # Probabilistic approval rule driven by credit history & income-to-loan ratio
    score = credit * 2.0 + (app_inc + co_inc) / (loan_amt * 50.0) - 0.8
    approved = np.where(score + rng.normal(0, 0.3, size=n) > 1.2, "Y", "N")

    return pd.DataFrame(
        {
            "Loan_ID": [f"TST{i:05d}" for i in range(n)],
            "Gender": rng.choice(["Male", "Female"], size=n),
            "Married": rng.choice(["Yes", "No"], size=n),
            "Dependents": rng.choice(["0", "1", "2", "3+"], size=n),
            "Education": rng.choice(["Graduate", "Not Graduate"], size=n),
            "Self_Employed": rng.choice(["No", "Yes"], size=n),
            "ApplicantIncome": app_inc,
            "CoapplicantIncome": co_inc,
            "LoanAmount": loan_amt,
            "Loan_Amount_Term": term,
            "Credit_History": credit,
            "Property_Area": rng.choice(["Urban", "Semiurban", "Rural"], size=n),
            "Loan_Purpose": purpose,
            "Loan_Status": approved,
        }
    )


def test_train_explain_and_registry_roundtrip(tmp_path: Path) -> None:
    df = _make_synthetic_bank_df()
    meta = {
        "bank_id": "Test_Retail_Bank",
        "display_name": "Test Retail Bank",
        "category": "private",
        "identity": "Private bank — retail loans",
        "supported_loan_types": ["Home", "Personal", "Vehicle"],
        "is_retail": True,
        "historical_approval_rate": 0.65,
    }
    bundle, report = train_single_bank("Test_Retail_Bank", df, meta, cv_folds=3)
    assert 0.5 <= report["roc_auc"] <= 1.0
    assert 0.0 <= report["brier_score"] <= 0.5

    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)
    joblib.dump(bundle, models_dir / "Test_Retail_Bank.joblib", compress=3)
    (tmp_path / "bank_metadata.json").write_text(
        json.dumps({"Test_Retail_Bank": meta}), encoding="utf-8"
    )
    (tmp_path / "model_manifest.json").write_text(
        json.dumps({"schema_version": "2.0.0", "bank_count": 1}), encoding="utf-8"
    )
    (tmp_path / "metrics_summary.json").write_text(
        json.dumps({"banks_trained": 1, "aggregate_per_bank_metrics": {}}), encoding="utf-8"
    )

    registry = ModelRegistry(artifacts_dir=tmp_path)
    registry.load()
    assert registry.bank_count == 1

    # Even an unseen Loan_Purpose ('Agriculture') must not crash inference
    risky_applicant = LoanApplicationInput(
        applicant_income=25_000,
        coapplicant_income=0,
        loan_amount_thousands=1800,
        loan_term_months=120,
        credit_history=0.0,
        loan_purpose="Agriculture",
    )
    pred = registry.predict_one("Test Retail Bank", risky_applicant, include_explanation=True, include_advice=True)
    assert 0.0 <= pred["approval_probability"] <= 100.0
    assert pred["verdict"] in ("Approved", "Rejected")
    assert pred["product_eligible"] is False
    assert "all_factors" in pred["explanation"]
    assert len(pred["counterfactuals"]) >= 1

    expl = explain_prediction(bundle["explain_pipeline"], risky_applicant)
    assert isinstance(expl["all_factors"], list)


def test_production_artifacts_contract() -> None:
    """Verify trained production artifacts load cleanly and obey output contracts."""
    from loansathi_ml.config import ARTIFACTS_DIR

    if not (ARTIFACTS_DIR / "model_manifest.json").exists():
        return

    registry = ModelRegistry(artifacts_dir=ARTIFACTS_DIR)
    registry.load()
    assert registry.bank_count == 57

    sample = LoanApplicationInput(
        gender="Male",
        married="Yes",
        dependents="1",
        education="Graduate",
        self_employed="No",
        property_area="Urban",
        loan_purpose="Home",
        applicant_income=75_000,
        coapplicant_income=20_000,
        loan_amount_thousands=1500,
        loan_term_months=240,
        credit_history=1.0,
    )
    res = registry.predict_all(sample, include_advice=True)
    assert res["total_banks"] == 57
    assert res["eligible_banks_count"] > 0
    assert res["not_applicable_count"] > 0
    for row in res["eligible_approved"] + res["eligible_rejected"]:
        assert 0.0 <= row["approval_probability"] <= 100.0
        assert 50.0 <= row["roc_auc"] <= 100.0
