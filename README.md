# LoanSathi — Explainable Multi-Bank Loan Underwriting Engine

> **One application. 57 Indian banks. Calibrated approval probabilities, product-fit routing, SHAP feature attribution, and counterfactual financial advice.**

[![CI](https://github.com/rat-sh/loan-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/rat-sh/loan-predictor/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![Django 5.2 + Django Ninja](https://img.shields.io/badge/API-Django%205.2%20%2B%20Ninja-0c4b33)
![scikit-learn + SHAP](https://img.shields.io/badge/ML-scikit--learn%20%2B%20SHAP-f89939)

**Live Demo** → [loan-predictor-drea.onrender.com](https://loan-predictor-drea.onrender.com) · **Interactive API Docs** → `/api/docs`

---

## What Real-World Problems This Solves

Applying for a loan in India is fragmented and opaque: borrowers submit blind applications across public banks, private banks, small finance banks, and foreign lenders without knowing which institution matches their loan product, how their **FOIR (Fixed Obligation-to-Income Ratio)** affects affordability, or *why* an application gets rejected.

**LoanSathi solves 5 concrete credit-discovery problems end-to-end:**

| Real-World Problem | How LoanSathi Solves It |
|---|---|
| **1. Blind Multi-Bank Applications & Hard Credit Pulls** | Evaluates **57 Indian financial institutions** in a single startup-cached pass (no per-request disk reloads) before a borrower submits formal applications that trigger multiple CIBIL inquiries. |
| **2. Institutional vs. Retail Product Mismatch** | Uses structured bank metadata (`artifacts/bank_metadata.json`) for **Product-Eligibility Routing** — automatically separating corporate/niche lenders (e.g., *JP Morgan India*, *EXIM Bank*, *NABARD*, *NHB*) from eligible retail banks so users get an honest **Product-Eligible Score**. |
| **3. Black-Box Rejections ("Why Was I Rejected?")** | Provides **SHAP / log-odds local feature explanations** for every prediction, surfacing the top positive drivers and risk factors (e.g., *Credit History*, *FOIR Ratio*, *Loan-to-Annual Income*). |
| **4. No Actionable Path Forward** | Runs a **Counterfactual "What-If" Advisor** that quantifies concrete adjustments — e.g., *"Reduce loan amount by 25%"*, *"Extend tenure to 360 months"*, or *"Add a co-applicant"* — showing the exact new FOIR and how many additional banks unlock. |
| **5. Uncalibrated Confidence & Hidden Affordability Risk** | Computes **reducing-balance monthly EMI & FOIR health** (`Healthy ≤ 40%`, `Moderate 40–55%`, `High Risk > 55%`) alongside **Platt-calibrated (`CalibratedClassifierCV`) approval probabilities** and a complete PDF/JSON report + OpenAPI REST API. |

---

## System Architecture

```mermaid
flowchart LR
    U["Web UI / REST Client"] --> V["Pydantic Validation<br/>LoanApplicationInput"]
    V --> FE["Domain Feature Engineering<br/>EMI, FOIR, Loan-to-Income, Log Scales"]
    V --> R["Product-Eligibility Router<br/>57 Bank Profiles"]
    R --> M["Startup-Cached Model Registry<br/>57 Calibrated Pipelines (7.7 MB)"]
    M --> P["Calibrated Probabilities<br/>& Eligibility Score"]
    M --> E["SHAP / Linear Explainer<br/>Top Positive & Risk Drivers"]
    M --> CF["Counterfactual Advisor<br/>What-If Bank Unlocking"]
    P --> DB["Anonymized Telemetry<br/>PredictionLog (Zero PII)"]
```

---

## Verified ML & Engineering Upgrades (Intern → Production)

| Dimension | Initial Prototype | Production System (`v2.0`) |
|---|---|---|
| **Preprocessing & Leakage** | Imputed & label-encoded on full dataset before train/test split | Strict `sklearn.pipeline.Pipeline` + `ColumnTransformer` fit only inside CV/train folds |
| **Feature Engineering** | 12 raw columns only | +7 domain underwriting features (`EstimatedEMI`, `FOIR`, `TotalIncome`, `LoanToAnnualIncome`, `IncomePerDependent`, log scales) |
| **Model Selection & Calibration** | Hardcoded Random Forest on single 80/20 split, uncalibrated | 5-fold Stratified CV selecting best of Logistic Regression / RF / HistGB by **ROC-AUC** + `CalibratedClassifierCV` |
| **Artifact Footprint & Serving** | **113.92 MB** (`models/*.pkl`), reloaded 57× from disk per request | **7.70 MB** (`artifacts/models/*.joblib`, ~14.8× smaller), loaded once into RAM at startup |
| **API & Contracts** | HTML form POST only, crashes on blank inputs (`500 ValueError`) | Versioned **Django Ninja REST API** (`/api/v1/*`, Swagger `/api/docs`), Pydantic validation, `/health/` |
| **Quality & DevOps** | 0 tests, hardcoded `SECRET_KEY` & `ALLOWED_HOSTS` | `pytest` + `ruff` + `mypy` + GitHub Actions CI + non-root Docker with `HEALTHCHECK` |

### Verified Benchmark Results (`artifacts/metrics_summary.json`)

- **Banks Covered:** 57/57 (1,000 rows each = 57,000 domain-calibrated synthetic underwriting profiles; see [MODEL_CARD.md](MODEL_CARD.md) for full data disclosure)
- **Mean Holdout ROC-AUC:** **0.8863** | **Mean PR-AUC:** **0.8994** | **Mean F1-Macro:** **0.8742** | **Mean Brier Score:** **0.0896**
- **Model Family Winners (5-fold CV):** Logistic Regression (**44**), Random Forest (**9**), HistGradientBoosting (**4**)
- **Unified Pooled Benchmark (57k rows, HistGB + bank metadata):** ROC-AUC **0.9124**, PR-AUC **0.9478**, Brier **0.0873**

---

## Quick Start

### 1. Local Python (`uv` or `pip`)

```bash
git clone https://github.com/rat-sh/loan-predictor.git
cd loan-predictor

# Create virtual environment & install dependencies
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# Apply database migrations & run server
python manage.py migrate
python manage.py runserver
```

Open:
- **Web App:** `http://127.0.0.1:8000/`
- **Application Form:** `http://127.0.0.1:8000/loan/`
- **Swagger / OpenAPI Docs:** `http://127.0.0.1:8000/api/docs`
- **Health Check:** `http://127.0.0.1:8000/health/`

### 2. Docker

```bash
cd loan-predictor
docker build -t loansathi:v2 .
docker run -p 8000:8000 -e SECRET_KEY="replace-with-strong-key" loansathi:v2
```

### 3. Re-train All 57 Calibrated Models

```bash
python -m loansathi_ml.train --cv-folds 5 --workers 4
```

Outputs are saved to `artifacts/models/*.joblib`, `artifacts/bank_metadata.json`, `artifacts/metrics_summary.json`, and `artifacts/model_manifest.json`.

---

## REST API Example

```bash
curl -X POST http://127.0.0.1:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Male",
    "married": "Yes",
    "dependents": "1",
    "education": "Graduate",
    "self_employed": "No",
    "property_area": "Urban",
    "loan_purpose": "Home",
    "applicant_income": 75000,
    "coapplicant_income": 20000,
    "loan_amount_thousands": 1500,
    "loan_term_months": 240,
    "cibil_score": 760
  }'
```

Key endpoints:
- `GET /api/v1/health` — Liveness & model count
- `GET /api/v1/banks?category=private&loan_purpose=Home` — Filterable bank directory with metrics
- `GET /api/v1/metrics` — Aggregate CV, calibration, and benchmark metrics
- `POST /api/v1/predict` — Single-bank (`bank_name` provided) or all-banks calibrated underwriting
- `POST /api/v1/explain` — SHAP feature drivers + counterfactual recommendations for a bank

---

## Testing, Linting & Type Checking

```bash
ruff check src myapp mysite tests
mypy src myapp
pytest
```

---

## Project Structure

```
loan-predictor/
├── src/loansathi_ml/
│   ├── config.py              # Pydantic schemas, loan purposes, product-fit routing
│   ├── features.py            # EMI, FOIR, and leak-free DomainFeatureEngineer
│   ├── train.py               # 5-fold CV, calibration, unified benchmark, artifact writer
│   ├── explain.py             # SHAP / linear attribution & counterfactual advisor
│   ├── citizen.py             # Citizen Shield, RBI KFS rights, T&Cs, scheme & doc guides
│   └── registry.py            # Startup-cached thread-safe ModelRegistry
├── myapp/
│   ├── api.py                 # Django Ninja REST API + OpenAPI docs
│   ├── views.py               # Validated web views & telemetry logging
│   ├── models.py              # Anonymized PredictionLog model
│   └── apps.py                # Preloads ModelRegistry on server startup
├── mysite/
│   ├── settings.py            # Env-driven production settings + structured logging
│   └── urls.py                # Web + /api/ + /health/ routing
├── artifacts/
│   ├── models/                # 57 calibrated .joblib pipelines (7.70 MB total)
│   ├── bank_metadata.json     # Bank categories, identities & supported loan types
│   ├── metrics_summary.json   # Per-bank & pooled evaluation benchmarks
│   └── model_manifest.json    # Schema version & artifact manifest
├── tests/                     # Unit, pipeline, artifact contract, API & view tests
├── .github/workflows/ci.yml   # Ruff + Mypy + Pytest + Docker build CI
├── Dockerfile                 # Non-root Python 3.11 slim image + HEALTHCHECK
├── MODEL_CARD.md              # Transparency, data disclosure & fairness report
└── pyproject.toml             # Package metadata, pytest, ruff & mypy config
```

---

## License

MIT
