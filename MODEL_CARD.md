# Model Card — LoanSathi Multi-Bank Credit Underwriting Engine (v2.0)

## 1. Model Overview

- **System:** LoanSathi Multi-Bank Loan Approval & Underwriting Advisory Engine
- **Architecture:** Bank-specific leak-free `sklearn.pipeline.Pipeline` wrapped in 3-fold `CalibratedClassifierCV` (Platt scaling / sigmoid), selected via 5-fold Stratified Cross-Validation by ROC-AUC across 3 candidate families (`LogisticRegression`, `RandomForestClassifier`, `HistGradientBoostingClassifier`).
- **Scope:** 57 Indian banking & financial institutions (`public`, `private`, `small` finance, `foreign`, and `specialized` lenders).
- **Explainability:** Local feature attribution via `shap.TreeExplainer` (tree models) and exact log-odds attribution (linear models), plus deterministic counterfactual scenario simulation.

---

## 2. Training & Evaluation Data

- **Source:** `data/natural_bank_datasets.zip` (57 CSV datasets, 1,000 records per bank = 57,000 total records, plus `00_SUMMARY.csv` metadata).
- **Data Nature & Honesty Disclosure:** These datasets are **domain-calibrated synthetic underwriting datasets** engineered to mirror Indian lender segments (retail public/private banks, small finance banks, foreign/institutional banks, and specialized lenders like NABARD/SIDBI/EXIM/NHB/MUDRA), with ~5.1%–6.5% injected noise (`Anomaly_Cells%` in `00_SUMMARY.csv`). They should **not** be presented as proprietary real-world bank customer logs.
- **Target:** Binary `Loan_Status` (`Y` = Approved, `N` = Rejected).
- **Raw Features (12):** `Gender`, `Married`, `Dependents`, `Education`, `Self_Employed`, `Property_Area`, `Loan_Purpose`, `ApplicantIncome`, `CoapplicantIncome`, `LoanAmount` (thousands INR), `Loan_Amount_Term` (months), `Credit_History`.
- **Engineered Features (7, row-wise & leak-free):**
  - `TotalIncome` (`ApplicantIncome + CoapplicantIncome`)
  - `EstimatedEMI` (reducing-balance amortization using purpose-specific benchmark interest rates)
  - `FOIR` (Fixed Obligation-to-Income Ratio: `EstimatedEMI / TotalIncome`)
  - `LoanToAnnualIncome`
  - `IncomePerDependent`
  - `LogTotalIncome`, `LogLoanAmount`

---

## 3. Verified Evaluation Metrics (`artifacts/metrics_summary.json`)

Evaluated on a strict 20% stratified hold-out split per bank after 5-fold Stratified CV on the 80% training split (zero preprocessing leakage):

| Metric | Mean Across 57 Per-Bank Models | Unified Pooled Benchmark (57k rows, HistGB) |
|---|---|---|
| **ROC-AUC** | **0.8863** | **0.9124** |
| **PR-AUC** | **0.8994** | **0.9478** |
| **F1-Macro** | **0.8742** | **0.8681** |
| **Accuracy** | **0.8967** | **0.8935** |
| **Brier Score** *(lower is better)* | **0.0896** | **0.0873** |

### Winning Model Family Distribution (Selected via 5-Fold CV ROC-AUC)

- **Logistic Regression (`RobustScaler` + `OneHotEncoder` + `FOIR` features):** 44 / 57 banks
- **Random Forest (`max_depth=10, min_samples_leaf=4`):** 9 / 57 banks
- **Histogram Gradient Boosting (`max_depth=5`):** 4 / 57 banks

### Engineering Footprint Reduction

- **Legacy (`models/*.pkl`, 57 unbounded uncalibrated RFs):** `113.92 MB` loaded from disk per request
- **Production (`artifacts/models/*.joblib`, 57 calibrated pipelines):** **`7.70 MB`** (~14.8x smaller), preloaded once at startup

---

## 4. Fairness, Limitations & Responsible Use

- **Demographic Slice Check:** Across the 57 held-out test splits, the mean absolute predicted approval-rate gap between `Male` and `Female` profiles (`mean_gender_parity_gap`) is **0.0535 (5.35%)**.
- **Product-Scope Guardrail:** Institutional / corporate-only banks (`JP Morgan India`, `Bank of America India`, `Societe Generale India`) and single-purpose institutions (`NHB`, `NABARD`, `EXIM Bank`) are flagged as **Outside Product Scope** when a user applies for an incompatible retail loan, preventing artificial distortion of the Eligibility Score.
- **Intended Use:** Educational, portfolio, and pre-application advisory simulation. Outputs are **not** binding credit decisions or financial/legal advice; actual bank underwriting incorporates bureau inquiries, KYC, collateral valuation, existing EMIs, and RBI regulatory policies.
