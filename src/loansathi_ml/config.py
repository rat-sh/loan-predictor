"""Configuration, schemas, and bank metadata definitions for LoanSathi ML."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
LEGACY_MODELS_DIR = PROJECT_ROOT / "models"
DATA_ZIP_PATH = PROJECT_ROOT / "data" / "natural_bank_datasets.zip"

CATEGORICAL_COLS: list[str] = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area",
    "Loan_Purpose",
]

NUMERIC_COLS: list[str] = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
]

ENGINEERED_COLS: list[str] = [
    "TotalIncome",
    "EstimatedEMI",
    "FOIR",
    "LoanToAnnualIncome",
    "IncomePerDependent",
    "LogTotalIncome",
    "LogLoanAmount",
]

RAW_FEATURE_COLS: list[str] = CATEGORICAL_COLS + NUMERIC_COLS
TARGET_COL = "Loan_Status"
DROP_COLS = ["Loan_ID"]

LOAN_PURPOSES: tuple[str, ...] = (
    "Personal",
    "Home",
    "Education",
    "Vehicle",
    "Business",
    "Gold",
    "Agriculture",
    "MSME",
    "Trade",
    "Micro",
    "NRI",
    "Rural",
    "HighBusiness",
)

# Typical annual interest rates (%) per loan purpose for EMI/FOIR estimation
PURPOSE_INTEREST_RATES: dict[str, float] = {
    "Home": 8.75,
    "Vehicle": 9.50,
    "Education": 10.25,
    "Gold": 9.75,
    "Agriculture": 7.50,
    "Personal": 12.50,
    "Business": 13.00,
    "MSME": 11.50,
    "Trade": 11.00,
    "Micro": 18.00,
    "NRI": 9.25,
    "Rural": 9.00,
    "HighBusiness": 11.75,
}

GenderType = Literal["Male", "Female"]
MarriedType = Literal["Yes", "No"]
DependentsType = Literal["0", "1", "2", "3+"]
EducationType = Literal["Graduate", "Not Graduate"]
YesNoType = Literal["Yes", "No"]
PropertyAreaType = Literal["Urban", "Semiurban", "Rural"]


class LoanApplicationInput(BaseModel):
    """Validated applicant financial and demographic input."""

    gender: GenderType = "Male"
    married: MarriedType = "Yes"
    dependents: DependentsType = "0"
    education: EducationType = "Graduate"
    self_employed: YesNoType = "No"
    property_area: PropertyAreaType = "Urban"
    loan_purpose: str = Field("Home", description="Purpose of loan")

    applicant_income: float = Field(..., gt=0, le=100_000_000, description="Monthly income in INR")
    coapplicant_income: float = Field(0.0, ge=0, le=100_000_000, description="Monthly co-applicant income in INR")
    existing_monthly_emi: float = Field(0.0, ge=0, le=50_000_000, description="Existing monthly EMIs in INR")
    loan_amount_thousands: float = Field(..., gt=0, le=1_000_000, description="Loan amount in thousands of INR")
    loan_term_months: int = Field(360, ge=6, le=480, description="Loan tenure in months")
    credit_history: float = Field(1.0, description="1.0 for clean credit history, 0.0 for prior defaults")
    cibil_score: int | None = Field(None, ge=300, le=900, description="Optional CIBIL score (300-900)")

    @field_validator("loan_purpose")
    @classmethod
    def validate_loan_purpose(cls, value: str) -> str:
        cleaned = value.strip()
        if cleaned not in LOAN_PURPOSES:
            raise ValueError(
                f"Unsupported loan_purpose '{value}'. Must be one of: {', '.join(LOAN_PURPOSES)}"
            )
        return cleaned

    @field_validator("credit_history")
    @classmethod
    def validate_credit_history(cls, value: float) -> float:
        if value not in (0.0, 1.0):
            raise ValueError("credit_history must be 0.0 or 1.0")
        return float(value)

    @model_validator(mode="after")
    def sync_cibil_and_credit_history(self) -> LoanApplicationInput:
        if self.cibil_score is not None:
            self.credit_history = 1.0 if self.cibil_score >= 650 else 0.0
        return self

    def to_model_row(self) -> dict[str, object]:
        """Convert validated input to raw feature dictionary matching training DataFrame schema."""
        return {
            "Gender": self.gender,
            "Married": self.married,
            "Dependents": self.dependents,
            "Education": self.education,
            "Self_Employed": self.self_employed,
            "ApplicantIncome": float(self.applicant_income),
            "CoapplicantIncome": float(self.coapplicant_income),
            "LoanAmount": float(self.loan_amount_thousands),
            "Loan_Amount_Term": float(self.loan_term_months),
            "Credit_History": float(self.credit_history),
            "Property_Area": self.property_area,
            "Loan_Purpose": self.loan_purpose,
        }


def classify_bank_category(bank_id: str, identity: str) -> str:
    """Derive accurate bank category from bank identity metadata."""
    ident_lower = identity.lower()
    if "small finance" in ident_lower or ident_lower.startswith("sfb"):
        return "small"
    if "foreign bank" in ident_lower:
        return "foreign"
    if "public bank" in ident_lower or bank_id == "SBI":
        return "public"
    if "private bank" in ident_lower:
        return "private"
    return "specialized"


def is_product_eligible(supported_loan_types: list[str], loan_purpose: str, identity: str) -> tuple[bool, str]:
    """Determine whether a bank offers the requested loan product."""
    ident_lower = identity.lower()
    if "no retail" in ident_lower and loan_purpose not in supported_loan_types:
        return False, "Institutional / corporate bank — does not offer this retail product"
    if loan_purpose in supported_loan_types:
        return True, f"Offers {loan_purpose} loans"
    if not supported_loan_types:
        return True, "General eligibility"
    return (
        False,
        f"Specializes in {', '.join(supported_loan_types[:4])} — {loan_purpose} is outside core product scope",
    )
