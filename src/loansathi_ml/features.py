"""Domain-specific financial feature engineering for Indian loan underwriting."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from loansathi_ml.config import (
    CATEGORICAL_COLS,
    ENGINEERED_COLS,
    NUMERIC_COLS,
    PURPOSE_INTEREST_RATES,
)

ALL_NUMERIC_COLS: list[str] = NUMERIC_COLS + ENGINEERED_COLS


def compute_monthly_emi(
    loan_amount_thousands: float,
    annual_rate_pct: float,
    term_months: int | float,
) -> float:
    """Calculate monthly reducing-balance EMI in INR.

    Args:
        loan_amount_thousands: Principal in thousands of INR (dataset scale).
        annual_rate_pct: Annual interest rate in percent (e.g. 8.75).
        term_months: Repayment tenure in months.
    """
    principal = max(0.0, float(loan_amount_thousands)) * 1000.0
    months = max(1.0, float(term_months))
    if principal <= 0.0:
        return 0.0

    monthly_rate = (float(annual_rate_pct) / 100.0) / 12.0
    if monthly_rate <= 0.0:
        return principal / months

    factor = (1.0 + monthly_rate) ** months
    return float(principal * monthly_rate * factor / (factor - 1.0))


def parse_dependents_numeric(series: pd.Series) -> np.ndarray:
    """Convert Dependents strings ('0', '1', '2', '3+') to numeric counts."""
    cleaned = series.astype(str).str.strip().replace({"3+": "3", "nan": "0", "None": "0", "": "0"})
    arr = pd.to_numeric(cleaned, errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(dtype=float)
    return np.asarray(arr, dtype=float)


def compute_financial_summary(
    applicant_income: float,
    coapplicant_income: float,
    loan_amount_thousands: float,
    loan_term_months: int,
    loan_purpose: str,
    existing_monthly_emi: float = 0.0,
) -> dict[str, Any]:
    """Return user-facing affordability metrics (EMI, total FOIR, fee range, interest)."""
    total_income = max(0.0, float(applicant_income)) + max(0.0, float(coapplicant_income))
    existing_emi = max(0.0, float(existing_monthly_emi))
    rate = PURPOSE_INTEREST_RATES.get(loan_purpose, 10.5)
    emi = compute_monthly_emi(loan_amount_thousands, rate, loan_term_months)
    total_emi = emi + existing_emi
    foir = total_emi / total_income if total_income > 0 else 1.0
    principal = max(0.0, float(loan_amount_thousands)) * 1000.0
    total_payable = emi * max(1, int(loan_term_months))
    total_interest = max(0.0, total_payable - principal)
    loan_to_annual = principal / (total_income * 12.0) if total_income > 0 else 10.0

    # Safe EMI headroom assuming 45% FOIR ceiling
    safe_new_emi_headroom = max(0.0, (0.45 * total_income) - existing_emi)
    # Typical Indian retail bank processing fees (0.5% to 2.0% + 18% GST)
    proc_fee_min = round(principal * 0.005 * 1.18, 0)
    proc_fee_max = round(principal * 0.020 * 1.18, 0)
    net_disbursal_min = max(0.0, round(principal - proc_fee_max, 0))
    net_disbursal_max = max(0.0, round(principal - proc_fee_min, 0))

    # Compare 3 tenure options so citizens understand EMI vs total interest tradeoff
    selected_months = max(6, int(loan_term_months))
    candidate_tenures = sorted(
        {
            max(12, selected_months // 2),
            selected_months,
            min(360, max(selected_months, selected_months + 60)),
        }
    )
    tenure_comparison = []
    for m in candidate_tenures:
        t_emi = compute_monthly_emi(loan_amount_thousands, rate, m)
        t_interest = max(0.0, (t_emi * m) - principal)
        tenure_comparison.append(
            {
                "months": m,
                "years": round(m / 12.0, 1),
                "emi": round(t_emi, 0),
                "total_interest": round(t_interest, 0),
                "is_selected": m == selected_months,
            }
        )

    if foir <= 0.40:
        foir_status = "Healthy"
    elif foir <= 0.55:
        foir_status = "Moderate"
    else:
        foir_status = "High Risk"

    return {
        "total_monthly_income": round(total_income, 2),
        "existing_monthly_emi": round(existing_emi, 2),
        "estimated_interest_rate_pct": round(rate, 2),
        "estimated_emi": round(emi, 2),
        "total_monthly_emi": round(total_emi, 2),
        "safe_new_emi_headroom": round(safe_new_emi_headroom, 2),
        "foir_ratio": round(foir, 4),
        "foir_pct": round(foir * 100.0, 1),
        "foir_status": foir_status,
        "loan_to_annual_income": round(loan_to_annual, 2),
        "total_payable": round(total_payable, 2),
        "total_interest": round(total_interest, 2),
        "processing_fee_min": proc_fee_min,
        "processing_fee_max": proc_fee_max,
        "net_disbursal_min": net_disbursal_min,
        "net_disbursal_max": net_disbursal_max,
        "tenure_comparison": tenure_comparison,
    }


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless transformer adding Indian banking underwriting ratios.

    Outputs a DataFrame containing both original columns and engineered
    financial features, ensuring zero cross-row data leakage.
    """

    def fit(self, X: pd.DataFrame, y: object = None) -> DomainFeatureEngineer:
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)

        for col in NUMERIC_COLS:
            if col not in df.columns:
                df[col] = np.nan
            df[col] = pd.to_numeric(df[col], errors="coerce")

        for col in CATEGORICAL_COLS:
            if col not in df.columns:
                df[col] = np.nan

        app_inc = df["ApplicantIncome"].fillna(0.0).clip(lower=0.0)
        co_inc = df["CoapplicantIncome"].fillna(0.0).clip(lower=0.0)
        loan_amt = df["LoanAmount"].fillna(0.0).clip(lower=0.0)
        term = df["Loan_Amount_Term"].fillna(360.0).clip(lower=6.0)
        deps = parse_dependents_numeric(df["Dependents"])

        purposes = df["Loan_Purpose"].astype(str).map(PURPOSE_INTEREST_RATES).fillna(10.5).to_numpy()
        emis = np.array(
            [
                compute_monthly_emi(amt, rate, t)
                for amt, rate, t in zip(loan_amt.to_numpy(), purposes, term.to_numpy(), strict=True)
            ],
            dtype=float,
        )

        total_income = (app_inc + co_inc).to_numpy(dtype=float)
        safe_income = np.where(total_income > 0, total_income, 1.0)

        df["TotalIncome"] = total_income
        df["EstimatedEMI"] = emis
        df["FOIR"] = np.clip(emis / safe_income, 0.0, 5.0)
        df["LoanToAnnualIncome"] = np.clip((loan_amt.to_numpy() * 1000.0) / (safe_income * 12.0), 0.0, 50.0)
        df["IncomePerDependent"] = total_income / (deps + 1.0)
        df["LogTotalIncome"] = np.log1p(total_income)
        df["LogLoanAmount"] = np.log1p(loan_amt.to_numpy())

        ordered = CATEGORICAL_COLS + ALL_NUMERIC_COLS
        extra_cols = [c for c in df.columns if c not in ordered and c != "Loan_Status"]
        return df[ordered + extra_cols]
