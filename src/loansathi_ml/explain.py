"""SHAP feature attribution and counterfactual advisory engine."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from loansathi_ml.config import LoanApplicationInput
from loansathi_ml.features import compute_financial_summary

if TYPE_CHECKING:
    from loansathi_ml.registry import ModelRegistry

logger = logging.getLogger(__name__)

FEATURE_DISPLAY_NAMES: dict[str, str] = {
    "ApplicantIncome": "Applicant Income",
    "CoapplicantIncome": "Co-applicant Income",
    "LoanAmount": "Loan Amount",
    "Loan_Amount_Term": "Loan Tenure",
    "Credit_History": "Credit History",
    "TotalIncome": "Combined Household Income",
    "EstimatedEMI": "Estimated Monthly EMI",
    "FOIR": "FOIR (EMI-to-Income Ratio)",
    "LoanToAnnualIncome": "Loan-to-Annual Income",
    "IncomePerDependent": "Income per Dependent",
    "LogTotalIncome": "Income Scale",
    "LogLoanAmount": "Loan Size Scale",
    "Gender": "Gender",
    "Married": "Marital Status",
    "Dependents": "Dependents",
    "Education": "Education",
    "Self_Employed": "Employment Type",
    "Property_Area": "Property Area",
    "Loan_Purpose": "Loan Purpose",
}


def _map_transformed_col_to_source(col_name: str) -> str:
    """Map ColumnTransformer output name back to readable source feature name."""
    raw = col_name.split("__", 1)[-1]
    if raw in FEATURE_DISPLAY_NAMES:
        return raw
    for candidate in FEATURE_DISPLAY_NAMES:
        if raw.startswith(f"{candidate}_"):
            return candidate
    return raw


def _extract_shap_vector(pipeline: Pipeline, df_row: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Compute per-transformed-feature attribution values for positive class (Approved)."""
    engineered = pipeline.named_steps["engineer"].transform(df_row)
    prep = pipeline.named_steps["prep"]
    X_trans = prep.transform(engineered)
    feat_names = list(prep.get_feature_names_out())
    clf = pipeline.named_steps["clf"]

    if isinstance(clf, LogisticRegression):
        # Exact centered feature contribution in log-odds space
        values = np.asarray(X_trans[0], dtype=float) * np.asarray(clf.coef_[0], dtype=float)
        return values, feat_names

    import shap

    explainer = shap.TreeExplainer(clf)
    raw_shap = explainer.shap_values(X_trans)

    if isinstance(raw_shap, list):
        # Binary classifier returning [class_0_array, class_1_array]
        arr = np.asarray(raw_shap[1] if len(raw_shap) > 1 else raw_shap[0], dtype=float)
        return arr[0], feat_names

    arr = np.asarray(raw_shap, dtype=float)
    if arr.ndim == 3:
        # Shape (n_samples, n_features, n_classes)
        return arr[0, :, 1], feat_names
    return arr[0], feat_names


def explain_prediction(
    explain_pipeline: Pipeline,
    payload: LoanApplicationInput,
    top_k: int = 3,
) -> dict[str, list[dict[str, Any]]]:
    """Return top positive and negative SHAP drivers for a single bank prediction."""
    row = payload.to_model_row()
    df_row = pd.DataFrame([row])

    try:
        shap_vec, feat_names = _extract_shap_vector(explain_pipeline, df_row)
    except Exception as exc:
        logger.warning("SHAP computation fallback triggered: %s", exc)
        return {"positive_drivers": [], "risk_factors": [], "all_factors": []}

    grouped: dict[str, float] = {}
    for col_name, val in zip(feat_names, shap_vec, strict=True):
        source = _map_transformed_col_to_source(col_name)
        grouped[source] = grouped.get(source, 0.0) + float(val)

    # Suppress tiny near-zero contributions
    factors: list[dict[str, Any]] = []
    total_abs = sum(abs(v) for v in grouped.values()) or 1.0
    for key, val in grouped.items():
        if abs(val) < 1e-4:
            continue
        factors.append(
            {
                "feature": key,
                "label": FEATURE_DISPLAY_NAMES.get(key, key),
                "impact": round(val, 4),
                "relative_pct": round(abs(val) / total_abs * 100.0, 1),
                "direction": "positive" if val >= 0 else "negative",
            }
        )

    positive = sorted([f for f in factors if f["impact"] > 0], key=lambda x: x["impact"], reverse=True)[:top_k]
    negative = sorted([f for f in factors if f["impact"] < 0], key=lambda x: x["impact"])[:top_k]
    ranked = sorted(factors, key=lambda x: abs(x["impact"]), reverse=True)

    return {
        "positive_drivers": positive,
        "risk_factors": negative,
        "all_factors": ranked[:8],
    }


def generate_counterfactuals(
    registry: ModelRegistry,
    payload: LoanApplicationInput,
    bank_id: str | None = None,
) -> list[dict[str, Any]]:
    """Simulate realistic financial adjustments in one batch and report probability/approval gains."""
    from loansathi_ml.config import is_product_eligible

    registry.ensure_loaded()
    recommendations: list[dict[str, Any]] = []
    scenarios: list[tuple[str, str, LoanApplicationInput]] = []

    # 1. Credit history repair (if currently bad)
    if payload.credit_history == 0.0:
        scenarios.append(
            (
                "Improve Credit History (CIBIL 650+)",
                "Clearing overdue accounts and maintaining 6+ months of on-time payments",
                payload.model_copy(update={"credit_history": 1.0, "cibil_score": 720}),
            )
        )

    # 2. Reduce loan amount by 25%
    reduced_loan = round(max(10.0, payload.loan_amount_thousands * 0.75), 1)
    if reduced_loan < payload.loan_amount_thousands:
        reduced_inr = round(reduced_loan * 1000.0)
        scenarios.append(
            (
                f"Reduce Loan Amount by 25% (to ₹{reduced_inr:,})",
                "Lowers monthly EMI burden and improves Debt-to-Income (FOIR)",
                payload.model_copy(update={"loan_amount_thousands": reduced_loan}),
            )
        )

    # 3. Extend tenure to 360 months (if currently shorter)
    if payload.loan_term_months < 360:
        scenarios.append(
            (
                "Extend Loan Tenure to 30 Years (360 months)",
                "Spreads repayment to lower monthly EMI and FOIR ratio",
                payload.model_copy(update={"loan_term_months": 360}),
            )
        )

    # 4. Add co-applicant income
    co_boost = payload.coapplicant_income + max(15000.0, round(payload.applicant_income * 0.4, -3))
    scenarios.append(
        (
            f"Add Co-applicant Income (₹{co_boost:,.0f}/month)",
            "Increases combined household repayment capacity",
            payload.model_copy(update={"coapplicant_income": co_boost}),
        )
    )

    if not scenarios:
        return []

    batch_df = pd.DataFrame(
        [payload.to_model_row(), *[mod.to_model_row() for _, _, mod in scenarios]]
    )

    if bank_id is not None:
        resolved = registry.resolve_bank_id(bank_id)
        if resolved is None:
            return []
        target_ids = [resolved]
    else:
        target_ids = [
            bid
            for bid in sorted(registry._bundles)
            if is_product_eligible(
                registry._bank_meta.get(bid, {}).get("supported_loan_types", []),
                payload.loan_purpose,
                registry._bank_meta.get(bid, {}).get("identity", ""),
            )[0]
        ]

    if not target_ids:
        return []

    # Shape: (n_banks, 1 + n_scenarios)
    prob_matrix = np.vstack(
        [registry._bundles[bid]["calibrated_model"].predict_proba(batch_df)[:, 1] for bid in target_ids]
    )
    base_probs = prob_matrix[:, 0]
    base_prob = float(np.mean(base_probs) * 100.0)
    base_approved = int(np.sum(base_probs >= 0.5))

    for idx, (title, rationale, mod_payload) in enumerate(scenarios, start=1):
        scen_probs = prob_matrix[:, idx]
        new_prob = float(np.mean(scen_probs) * 100.0)
        new_approved = int(np.sum(scen_probs >= 0.5))
        fin = compute_financial_summary(
            mod_payload.applicant_income,
            mod_payload.coapplicant_income,
            mod_payload.loan_amount_thousands,
            mod_payload.loan_term_months,
            mod_payload.loan_purpose,
            existing_monthly_emi=mod_payload.existing_monthly_emi,
        )
        prob_delta = round(new_prob - base_prob, 1)
        bank_delta = new_approved - base_approved

        if prob_delta > 0.5 or bank_delta > 0:
            recommendations.append(
                {
                    "action": title,
                    "rationale": rationale,
                    "new_foir_pct": fin["foir_pct"],
                    "new_estimated_emi": fin["estimated_emi"],
                    "baseline_probability_pct": round(base_prob, 1),
                    "new_probability_pct": round(new_prob, 1),
                    "probability_gain_pct": prob_delta,
                    "baseline_approved_banks": base_approved,
                    "new_approved_banks": new_approved,
                    "unlocked_banks": bank_delta,
                }
            )

    recommendations.sort(key=lambda r: (r["unlocked_banks"], r["probability_gain_pct"]), reverse=True)
    return recommendations
