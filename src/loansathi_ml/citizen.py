"""Citizen-first borrower protection, RBI KFS checklist, scheme matcher, and document guide."""

from __future__ import annotations

from typing import Any

from loansathi_ml.config import LoanApplicationInput


def _recommended_schemes(payload: LoanApplicationInput) -> list[dict[str, str]]:
    schemes: list[dict[str, str]] = []
    purpose = payload.loan_purpose

    if purpose in ("Business", "MSME", "Micro", "Trade", "HighBusiness"):
        schemes.append(
            {
                "name": "Pradhan Mantri MUDRA Yojana (PMMY)",
                "fit": "Loans up to ₹10–20 Lakh (Shishu / Kishore / Tarun) for micro & small enterprises without heavy collateral.",
                "tip": "Prefer public sector banks, MUDRA Bank, or Small Finance Banks for lower fees.",
            }
        )
        schemes.append(
            {
                "name": "CGTMSE Credit Guarantee Scheme",
                "fit": "Collateral-free MSME term & working-capital credit backed by SIDBI/Govt of India.",
                "tip": "Ask your bank branch for CGTMSE coverage instead of high-interest unsecured NBFC loans.",
            }
        )

    if purpose in ("Agriculture", "Rural"):
        schemes.append(
            {
                "name": "Kisan Credit Card (KCC) & NABARD Refinance",
                "fit": "Subsidized crop/allied-activity credit with prompt-repayment interest subvention.",
                "tip": "Apply through SBI, regional public banks, or NABARD-linked rural credit channels.",
            }
        )

    if purpose == "Home":
        schemes.append(
            {
                "name": "PMAY-Urban / Women Co-Borrower Advantage",
                "fit": "Interest/subsidy support for eligible first-time urban/semi-urban buyers + lower stamp duty & rate concessions for female co-owners.",
                "tip": "Check NHB-refinanced housing lenders and public banks for zero prepayment penalty on floating-rate home loans.",
            }
        )

    if purpose == "Education":
        schemes.append(
            {
                "name": "PM-Vidyalaxmi / CSIS Interest Subsidy",
                "fit": "Central Sector Interest Subsidy during moratorium for eligible families + unified bank portal.",
                "tip": "Public banks offer standardized education loan moratoriums without aggressive upfront fees.",
            }
        )

    if purpose == "Gold":
        schemes.append(
            {
                "name": "Secured Bank Gold Loan",
                "fit": "Faster approval even with thin or recovering CIBIL history at much lower interest than instant digital loan apps.",
                "tip": "Compare public & Kerala/South-based retail banks for lowest per-gram valuation charges.",
            }
        )

    if not schemes:
        schemes.append(
            {
                "name": "Public Bank & Small Finance Bank First Approach",
                "fit": "Lower processing fees and transparent RBI Key Facts Statement (KFS) disclosures.",
                "tip": "Avoid unverified instant loan apps demanding phone contacts or SMS permissions.",
            }
        )

    return schemes


def _document_checklist(payload: LoanApplicationInput) -> list[dict[str, str]]:
    docs: list[dict[str, str]] = [
        {
            "item": "PAN & Aadhaar (Exact Name/DOB Match)",
            "why": "Even a minor spelling mismatch between PAN, Aadhaar, and bank account causes silent e-KYC rejection.",
        },
        {
            "item": "Last 6 Months Bank Statement",
            "why": "Banks verify regular salary/business credits, cheque bounces, and hidden EMIs.",
        },
    ]

    if payload.self_employed == "Yes":
        docs.extend(
            [
                {
                    "item": "Last 2–3 Years ITR + Computation of Income",
                    "why": "Primary income proof for self-employed professionals and business owners.",
                },
                {
                    "item": "Business Registration / GST Returns / Udyam Certificate",
                    "why": "Establishes business vintage (typically 2+ years) and unlocks MSME/MUDRA rates.",
                },
            ]
        )
    else:
        docs.extend(
            [
                {
                    "item": "Last 3 Months Salary Slips",
                    "why": "Confirms net take-home salary and employer stability.",
                },
                {
                    "item": "Form 16 (Last 2 Years) / Employment ID",
                    "why": "Required by public & tier-1 private banks for income verification.",
                },
            ]
        )

    purpose_docs = {
        "Home": (
            "Property Title Deed, Sale Agreement & Approved Plan",
            "Mandatory for legal & technical property valuation before sanction.",
        ),
        "Education": (
            "University Admission Letter & Fee Schedule",
            "Required to verify institution tier and moratorium tenure.",
        ),
        "Vehicle": (
            "Dealer Proforma Invoice",
            "Determines on-road LTV (Loan-to-Value) financing limit.",
        ),
        "Agriculture": (
            "Land Holding Record (7/12 Extract / Khasra-Khatauni)",
            "Verifies cultivation status for KCC/agricultural credit.",
        ),
    }
    if payload.loan_purpose in purpose_docs:
        title, why = purpose_docs[payload.loan_purpose]
        docs.append({"item": title, "why": why})

    return docs


def _build_action_steps(
    payload: LoanApplicationInput,
    financial: dict[str, Any],
    approved_count: int,
) -> list[str]:
    steps: list[str] = []
    foir_pct = float(financial.get("foir_pct", 0.0))
    total_income = float(financial.get("total_monthly_income", 0.0))
    existing_emi = float(financial.get("existing_monthly_emi", 0.0))

    if payload.credit_history == 0.0 or (payload.cibil_score is not None and payload.cibil_score < 700):
        steps.append(
            "Credit Repair First: Pull your free annual CIBIL report, clear overdue balances, keep credit card usage below 30%, and watch out for 'Settled' tags (request 'Closed' status after full payment)."
        )

    if foir_pct > 50.0:
        safe_cap = max(0.0, round(0.45 * total_income - existing_emi, 0))
        steps.append(
            f"Reduce Debt Burden (FOIR {foir_pct:.1f}%): Most Indian banks cap total EMIs at 40%–50% of monthly income. Target a new EMI around ₹{safe_cap:,.0f}/month by extending tenure or lowering loan size."
        )

    if approved_count > 0:
        steps.append(
            "Protect Your CIBIL Score: Apply only to your Top 2–3 recommended banks below. Submitting 5+ applications triggers multiple hard inquiries that drop your score."
        )
    else:
        steps.append(
            "Avoid Predatory Loan Apps: Do not shotgun-apply across instant apps. Try adding an earning co-applicant, pledging collateral/gold, or reducing the requested loan amount first."
        )

    return steps


def _terms_and_conditions_guide(payload: LoanApplicationInput) -> list[dict[str, str]]:
    """Explain real-world loan terms & conditions in plain language before signing."""
    prepayment_note = (
        "Under RBI rules, banks cannot charge prepayment or foreclosure penalties on floating-rate loans taken by individual borrowers."
        if payload.loan_purpose in ("Home", "Education")
        else "Fixed-rate personal, vehicle, and business loans often carry a 2%–5% foreclosure penalty or lock-in period (6–12 months) if closed early."
    )
    return [
        {
            "clause": "1. Floating vs. Fixed Interest Rate",
            "plain_meaning": "A floating rate (linked to RBI's Repo Rate / EBLR) changes over time—your EMI or tenure adjusts when RBI changes rates. A fixed rate stays identical throughout.",
            "watch_out": "Ask for the exact spread above the Repo Rate and how often your rate resets.",
        },
        {
            "clause": "2. Early Closure / Prepayment Rules",
            "plain_meaning": prepayment_note,
            "watch_out": "Confirm in writing whether partial prepayments (e.g. from annual bonuses) are allowed penalty-free.",
        },
        {
            "clause": "3. Sanctioned Amount vs. Cash in Bank",
            "plain_meaning": "Banks deduct processing fees (0.5%–2% + 18% GST), stamp duty, and broken-period interest before transferring money.",
            "watch_out": "Loan insurance / credit shield is OPTIONAL—banks cannot force you to buy third-party insurance to approve your loan.",
        },
        {
            "clause": "4. Late Payment & Cheque Bounce Rules",
            "plain_meaning": "Under RBI's Penal Charges framework, lenders cannot charge compounding 'penal interest' on missed EMIs—only disclosed non-compounded penal charges.",
            "watch_out": "Keep at least 2 EMIs as buffer in your linked account to avoid NACH/ECS bounce charges and CIBIL drops.",
        },
        {
            "clause": "5. Co-Applicant & Guarantor Liability",
            "plain_meaning": "If you include a co-applicant or guarantor, both parties are 100% legally responsible for repayment.",
            "watch_out": "Even one missed EMI affects both the borrower's and co-applicant's CIBIL scores.",
        },
        {
            "clause": "6. 4-Stage Journey: Approval ≠ Instant Cash",
            "plain_meaning": "Stage 1: e-KYC & Income Check → Stage 2: Sanction Letter + Key Facts Statement (KFS) → Stage 3: Legal/Property Check & Agreement → Stage 4: Disbursal.",
            "watch_out": "Never pay any 'advance approval fee' to an agent or app before receiving an official bank KFS.",
        },
    ]


def _questions_for_bank_manager(payload: LoanApplicationInput) -> list[str]:
    questions = [
        "Can I get the official RBI Key Facts Statement (KFS) showing the exact Annual Percentage Rate (APR) before I sign?",
        "Is my interest rate floating (Repo-linked) or fixed, and what is the exact prepayment / foreclosure charge?",
        "What will be the exact net amount credited to my bank account after processing fees, GST, and stamp duty?",
        "Are any insurance policies optional? Please remove any optional bundled insurance unless I explicitly opt in.",
    ]
    if payload.loan_purpose == "Home":
        questions.append(
            "What are the legal & technical property valuation charges, and are they refundable if the property isn't approved?"
        )
    elif payload.loan_purpose in ("Business", "MSME", "Micro"):
        questions.append(
            "Does this loan qualify under PM MUDRA or CGTMSE so I don't need extra third-party collateral?"
        )
    else:
        questions.append(
            "If I miss a single payment due to an emergency, what is the exact penal charge and grace period?"
        )
    return questions


def build_citizen_shield(
    payload: LoanApplicationInput,
    financial: dict[str, Any],
    eligible_approved: list[dict[str, Any]],
    eligible_rejected: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build actionable citizen-protection guidance, KFS rights, T&Cs, schemes, and checklists."""
    top_picks = [
        {
            "bank_id": r.get("bank_id", ""),
            "bank": r.get("bank", ""),
            "category": r.get("category", "private"),
            "approval_probability": r.get("approval_probability", 0.0),
            "roc_auc": r.get("roc_auc", 0.0),
        }
        for r in eligible_approved[:3]
    ]
    approved_count = len(eligible_approved)
    eligible_total = approved_count + len(eligible_rejected)
    foir_pct = float(financial.get("foir_pct", 0.0))

    if approved_count >= max(1, int(eligible_total * 0.6)) and foir_pct <= 45.0:
        headline = "Strong Borrowing Position"
        summary = (
            f"You match {approved_count} of {eligible_total} eligible banks with a comfortable {foir_pct:.1f}% monthly EMI load. "
            "Apply to at most 2–3 top picks below to protect your CIBIL score from multiple hard inquiries."
        )
    elif approved_count > 0:
        headline = "Selective Eligibility — Apply Strategically"
        summary = (
            f"You match {approved_count} of {eligible_total} eligible banks (monthly EMI load: {foir_pct:.1f}%). "
            "Focus strictly on your top 2–3 banks or follow the improvement steps below before submitting forms."
        )
    else:
        headline = "High Rejection Risk — Pause Before Applying"
        summary = (
            f"0 of {eligible_total} eligible banks currently approve this profile (monthly EMI load: {foir_pct:.1f}%). "
            "Do not submit formal bank applications right now—every rejection hurts your CIBIL score. Use the recovery plan below first."
        )

    rbi_kfs_rights = [
        {
            "title": "Demand the RBI Key Facts Statement (KFS)",
            "detail": "Mandatory across commercial banks, SFBs, and NBFCs for retail & MSME loans—ask for it in a language you understand.",
        },
        {
            "title": "Check True APR (Annual Percentage Rate)",
            "detail": "Look beyond the headline rate: APR includes processing fees, documentation charges, and mandatory insurance.",
        },
        {
            "title": "Zero Hidden / Retroactive Fees",
            "detail": "Under RBI guidelines, lenders cannot levy any charge or prepayment fee not explicitly disclosed in your KFS.",
        },
        {
            "title": "Use Your Look-In / Review Window",
            "detail": "Banks must give borrowers a review window (typically at least 3 days for loans ≥7 days) before executing the contract.",
        },
    ]

    return {
        "headline": headline,
        "summary": summary,
        "top_picks": top_picks,
        "action_steps": _build_action_steps(payload, financial, approved_count),
        "schemes": _recommended_schemes(payload),
        "documents": _document_checklist(payload),
        "rbi_kfs_rights": rbi_kfs_rights,
        "terms_and_conditions": _terms_and_conditions_guide(payload),
        "questions_for_manager": _questions_for_bank_manager(payload),
    }
