"""Unit tests for domain financial math, feature engineering, and input schemas."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from loansathi_ml.config import LoanApplicationInput, is_product_eligible
from loansathi_ml.features import (
    DomainFeatureEngineer,
    compute_financial_summary,
    compute_monthly_emi,
)


def test_compute_monthly_emi_standard_home_loan() -> None:
    # ₹10,00,000 (1000 thousands) at 9% p.a. for 240 months ≈ ₹8,997.26
    emi = compute_monthly_emi(loan_amount_thousands=1000, annual_rate_pct=9.0, term_months=240)
    assert 8990 <= emi <= 9005


def test_compute_monthly_emi_edge_cases() -> None:
    assert compute_monthly_emi(0, 9.0, 240) == 0.0
    assert compute_monthly_emi(120, 0.0, 12) == pytest.approx(10000.0)


def test_financial_summary_foir_bands() -> None:
    healthy = compute_financial_summary(100_000, 0, 1000, 240, "Home")
    assert healthy["foir_status"] == "Healthy"
    assert float(healthy["foir_pct"]) < 40.0

    # Existing EMI pushes total FOIR into High Risk even when new loan alone is modest
    with_existing = compute_financial_summary(
        100_000, 0, 1000, 240, "Home", existing_monthly_emi=50_000
    )
    assert with_existing["foir_status"] == "High Risk"
    assert float(with_existing["foir_pct"]) > 55.0

    high_risk = compute_financial_summary(20_000, 0, 3000, 120, "Personal")
    assert high_risk["foir_status"] == "High Risk"
    assert float(high_risk["foir_pct"]) > 55.0


def test_domain_feature_engineer_handles_missing_and_zero_income() -> None:
    df = pd.DataFrame(
        [
            {
                "Gender": "Male",
                "Married": "Yes",
                "Dependents": "3+",
                "Education": "Graduate",
                "Self_Employed": "No",
                "Property_Area": "Urban",
                "Loan_Purpose": "Home",
                "ApplicantIncome": 0.0,
                "CoapplicantIncome": np.nan,
                "LoanAmount": 500.0,
                "Loan_Amount_Term": np.nan,
                "Credit_History": 1.0,
            }
        ]
    )
    out = DomainFeatureEngineer().transform(df)
    assert out["TotalIncome"].iloc[0] == 0.0
    assert out["IncomePerDependent"].iloc[0] == 0.0
    assert np.isfinite(out["FOIR"].iloc[0])
    assert np.isfinite(out["EstimatedEMI"].iloc[0])


def test_loan_application_input_validation_and_cibil_sync() -> None:
    good = LoanApplicationInput(
        applicant_income=60_000,
        loan_amount_thousands=1200,
        loan_purpose="Home",
        cibil_score=740,
        credit_history=0.0,
    )
    assert good.credit_history == 1.0

    poor = LoanApplicationInput(
        applicant_income=60_000,
        loan_amount_thousands=1200,
        loan_purpose="Home",
        cibil_score=580,
        credit_history=1.0,
    )
    assert poor.credit_history == 0.0

    with pytest.raises(ValidationError):
        LoanApplicationInput(
            applicant_income=-5000,
            loan_amount_thousands=100,
            loan_purpose="Home",
        )

    with pytest.raises(ValidationError):
        LoanApplicationInput(
            applicant_income=50_000,
            loan_amount_thousands=100,
            loan_purpose="Spaceship",
        )


def test_product_eligibility_routing() -> None:
    ok, _ = is_product_eligible(["Home", "Personal"], "Home", "Private bank")
    assert ok is True

    no_retail, _ = is_product_eligible(
        ["HighBusiness"],
        "Home",
        "Foreign bank — pure institutional/corporate, no retail loans",
    )
    assert no_retail is False

    nhb_personal, _ = is_product_eligible(["Home"], "Personal", "NHB — Housing / Home loans ONLY")
    assert nhb_personal is False


def test_citizen_shield_schemes_and_kfs() -> None:
    from loansathi_ml.citizen import build_citizen_shield

    msme = LoanApplicationInput(
        applicant_income=55_000,
        existing_monthly_emi=15_000,
        loan_amount_thousands=600,
        loan_term_months=60,
        loan_purpose="MSME",
        self_employed="Yes",
        cibil_score=610,
    )
    fin = compute_financial_summary(
        msme.applicant_income,
        msme.coapplicant_income,
        msme.loan_amount_thousands,
        msme.loan_term_months,
        msme.loan_purpose,
        existing_monthly_emi=msme.existing_monthly_emi,
    )
    shield = build_citizen_shield(msme, fin, [], [{"bank": "SBI"}])
    assert any("MUDRA" in s["name"] for s in shield["schemes"])
    assert any("KFS" in r["title"] or "Key Facts Statement" in r["title"] for r in shield["rbi_kfs_rights"])
    assert any("ITR" in d["item"] for d in shield["documents"])
    assert any("Credit Repair" in step for step in shield["action_steps"])
    assert len(shield["terms_and_conditions"]) == 6
    assert len(shield["questions_for_manager"]) >= 5
    assert len(fin["tenure_comparison"]) >= 2
    assert float(fin["net_disbursal_max"]) <= float(msme.loan_amount_thousands) * 1000.0


def test_indian_comma_template_filter() -> None:
    from myapp.templatetags.indian_format import format_inr

    assert format_inr(1500000) == "15,00,000"
    assert format_inr("65,000") == "65,000"
    assert format_inr(500) == "500"
    assert format_inr(12500000) == "1,25,00,000"
