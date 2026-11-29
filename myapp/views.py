"""Django views for LoanSathi web UI and health check."""

from __future__ import annotations

import logging
from typing import Any

from django.http import HttpRequest, HttpResponse, JsonResponse
from django.shortcuts import redirect, render
from pydantic import ValidationError

from loansathi_ml import __version__
from loansathi_ml.config import LOAN_PURPOSES, LoanApplicationInput
from loansathi_ml.registry import get_registry
from myapp.models import PredictionLog

logger = logging.getLogger(__name__)


def _parse_float(raw: str | None, field_label: str, default: float | None = None) -> float:
    text = (raw or "").replace(",", "").strip()
    if text == "":
        if default is not None:
            return default
        raise ValueError(f"{field_label} is required.")
    return float(text)


def _parse_optional_int(raw: str | None) -> int | None:
    text = (raw or "").replace(",", "").strip()
    if text == "":
        return None
    return int(float(text))


def _build_form_context(
    form_values: dict[str, Any] | None = None,
    errors: list[str] | None = None,
) -> dict[str, Any]:
    registry = get_registry()
    banks = registry.list_banks()
    return {
        "banks": banks,
        "bank_names": [b["display_name"] for b in banks],
        "loan_purposes": LOAN_PURPOSES,
        "form_values": form_values
        or {
            "gender": "Male",
            "married": "Yes",
            "dependents": "0",
            "education": "Graduate",
            "self_employed": "No",
            "property_area": "Urban",
            "loan_purpose": "Home",
            "applicant_income": "",
            "coapplicant_income": "",
            "existing_monthly_emi": "",
            "loan_amount": "",
            "loan_amount_inr": "",
            "loan_term": "240",
            "credit_history": "1.0",
            "cibil_score": "760",
            "bank_name": banks[0]["display_name"] if banks else "",
        },
        "errors": errors or [],
    }


def _safe_log_web(**kwargs: Any) -> None:
    try:
        PredictionLog.objects.create(source="web", **kwargs)
    except Exception as exc:
        logger.debug("Skipping web prediction log: %s", exc)


def home(request: HttpRequest) -> HttpResponse:
    """Landing page showing live verified model benchmarks."""
    registry = get_registry()
    summary = registry.get_metrics_summary()
    agg = summary.get("aggregate_per_bank_metrics", {})
    return render(
        request,
        "home.html",
        {
            "bank_count": registry.bank_count or 57,
            "mean_roc_auc_pct": round(float(agg.get("mean_roc_auc", 0.0)) * 100, 1),
            "mean_accuracy_pct": round(float(agg.get("mean_accuracy", 0.0)) * 100, 1),
            "model_families_count": len(summary.get("model_family_winners", {})) or 3,
        },
    )


def loan_form(request: HttpRequest) -> HttpResponse:
    """Loan application input page."""
    return render(request, "loan_form.html", _build_form_context())


def loan_result(request: HttpRequest) -> HttpResponse:
    """Validate application, run calibrated ML + SHAP + counterfactuals, and render results."""
    if request.method != "POST":
        return redirect("/loan/")

    post = request.POST
    form_values = {k: post.get(k, "") for k in post}
    errors: list[str] = []

    try:
        applicant_income = _parse_float(post.get("applicant_income"), "Applicant Income")
        coapplicant_income = _parse_float(post.get("coapplicant_income"), "Co-applicant Income", default=0.0)
        existing_monthly_emi = _parse_float(post.get("existing_monthly_emi"), "Existing Monthly EMIs", default=0.0)
        raw_inr = (post.get("loan_amount_inr") or "").replace(",", "").strip()
        raw_lakhs = (post.get("loan_amount_lakhs") or "").replace(",", "").strip()
        if raw_inr:
            loan_amount = float(raw_inr) / 1000.0
        elif raw_lakhs and not (post.get("loan_amount") or "").strip():
            loan_amount = float(raw_lakhs) * 100.0
        else:
            loan_amount = _parse_float(post.get("loan_amount"), "Loan Amount")
        loan_term = int(_parse_float(post.get("loan_term"), "Loan Term", default=360.0))
        credit_history = _parse_float(post.get("credit_history"), "Credit History", default=1.0)
        cibil_score = _parse_optional_int(post.get("cibil_score"))

        payload = LoanApplicationInput(
            gender=post.get("gender", "Male"),  # type: ignore[arg-type]
            married=post.get("married", "Yes"),  # type: ignore[arg-type]
            dependents=post.get("dependents", "0"),  # type: ignore[arg-type]
            education=post.get("education", "Graduate"),  # type: ignore[arg-type]
            self_employed=post.get("self_employed", "No"),  # type: ignore[arg-type]
            property_area=post.get("property_area", "Urban"),  # type: ignore[arg-type]
            loan_purpose=post.get("loan_purpose", "Home"),
            applicant_income=applicant_income,
            coapplicant_income=coapplicant_income,
            existing_monthly_emi=existing_monthly_emi,
            loan_amount_thousands=loan_amount,
            loan_term_months=loan_term,
            credit_history=credit_history,
            cibil_score=cibil_score,
        )
    except ValidationError as exc:
        for err in exc.errors():
            loc = ".".join(str(p) for p in err["loc"])
            errors.append(f"{loc}: {err['msg']}")
        return render(
            request,
            "loan_form.html",
            _build_form_context(form_values=form_values, errors=errors),
            status=400,
        )
    except ValueError as exc:
        errors.append(str(exc))
        return render(
            request,
            "loan_form.html",
            _build_form_context(form_values=form_values, errors=errors),
            status=400,
        )

    registry = get_registry()
    application_summary = {
        "gender": payload.gender,
        "married": payload.married,
        "dependents": payload.dependents,
        "education": payload.education,
        "self_employed": payload.self_employed,
        "property_area": payload.property_area,
        "loan_purpose": payload.loan_purpose,
        "applicant_income": payload.applicant_income,
        "coapplicant_income": payload.coapplicant_income,
        "existing_monthly_emi": payload.existing_monthly_emi,
        "loan_amount_thousands": payload.loan_amount_thousands,
        "loan_amount_inr": round(payload.loan_amount_thousands * 1000.0),
        "loan_amount_lakhs": round(payload.loan_amount_thousands / 100.0, 2),
        "loan_term_months": payload.loan_term_months,
        "credit_history": "Good (1.0)" if payload.credit_history == 1.0 else "Poor (0.0)",
        "cibil_score": payload.cibil_score,
    }
    api_input_payload = payload.model_dump()

    if "predict_one" in post:
        bank_name = (post.get("bank_name") or "").strip()
        if not bank_name:
            errors.append("Please select a bank to check.")
            return render(
                request,
                "loan_form.html",
                _build_form_context(form_values=form_values, errors=errors),
                status=400,
            )
        try:
            result_one = registry.predict_one(
                bank_name,
                payload,
                include_explanation=True,
                include_advice=True,
            )
        except KeyError as exc:
            errors.append(str(exc))
            return render(
                request,
                "loan_form.html",
                _build_form_context(form_values=form_values, errors=errors),
                status=404,
            )

        _safe_log_web(
            mode="single",
            bank_id=result_one["bank_id"],
            loan_purpose=payload.loan_purpose,
            foir_pct=result_one["financial_summary"]["foir_pct"],
            eligible_banks=1 if result_one["product_eligible"] else 0,
            approved_banks=1 if result_one["verdict"] == "Approved" else 0,
            top_verdict=result_one["verdict"],
            latency_ms=result_one["latency_ms"],
        )

        report_payload = {
            "mode": "single",
            "application": application_summary,
            "api_input": api_input_payload,
            "result_one": result_one,
        }
        return render(
            request,
            "result.html",
            {
                "mode": "single",
                "result_one": result_one,
                "financial": result_one["financial_summary"],
                "explanation": result_one.get("explanation", {}),
                "counterfactuals": result_one.get("counterfactuals", []),
                "citizen_shield": result_one.get("citizen_shield", {}),
                "application": application_summary,
                "report_payload": report_payload,
            },
        )

    # All-banks prediction mode
    all_res = registry.predict_all(payload, include_advice=True)
    _safe_log_web(
        mode="all",
        bank_id="",
        loan_purpose=payload.loan_purpose,
        foir_pct=all_res["financial_summary"]["foir_pct"],
        eligible_banks=all_res["eligible_banks_count"],
        approved_banks=all_res["approved_count"],
        top_verdict="Approved" if all_res["approved_count"] > 0 else "Rejected",
        latency_ms=all_res["latency_ms"],
    )

    report_payload = {
        "mode": "all",
        "application": application_summary,
        "api_input": api_input_payload,
        **all_res,
    }
    return render(
        request,
        "result.html",
        {
            "mode": "all",
            "all_res": all_res,
            "approved": all_res["eligible_approved"],
            "rejected": all_res["eligible_rejected"],
            "not_applicable": all_res["not_applicable"],
            "financial": all_res["financial_summary"],
            "explanation": all_res["top_explanation"],
            "counterfactuals": all_res["counterfactuals"],
            "citizen_shield": all_res.get("citizen_shield", {}),
            "application": application_summary,
            "total": all_res["eligible_banks_count"],
            "total_all": all_res["total_banks"],
            "report_payload": report_payload,
        },
    )


def health(request: HttpRequest) -> JsonResponse:
    """Lightweight JSON health check for container orchestration."""
    registry = get_registry()
    return JsonResponse(
        {
            "status": "ok" if registry.bank_count > 0 else "degraded",
            "version": __version__,
            "bank_models_loaded": registry.bank_count,
        }
    )
