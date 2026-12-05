"""Versioned REST API powered by Django Ninja with OpenAPI documentation."""

from __future__ import annotations

import logging
from typing import Any

from django.http import HttpRequest
from ninja import NinjaAPI
from ninja.errors import HttpError
from pydantic import Field

from loansathi_ml import __version__
from loansathi_ml.config import LoanApplicationInput, is_product_eligible
from loansathi_ml.registry import get_registry
from myapp.models import PredictionLog

logger = logging.getLogger(__name__)

api = NinjaAPI(
    title="LoanSathi Underwriting API",
    version=__version__,
    description=(
        "Explainable multi-bank loan approval prediction, calibrated probability scoring, "
        "SHAP feature attribution, and counterfactual financial advisory."
    ),
    docs_url="/docs",
)


class PredictRequest(LoanApplicationInput):
    """Prediction payload supporting single-bank or all-banks evaluation."""

    bank_name: str | None = Field(
        None,
        description="Optional bank ID or display name (e.g. 'SBI' or 'HDFC Bank'). Omit to run across all banks.",
    )
    include_explanation: bool = Field(True, description="Include SHAP feature drivers.")
    include_advice: bool = Field(True, description="Include counterfactual recommendations.")


class ExplainRequest(LoanApplicationInput):
    """Single-bank SHAP explanation & counterfactual request."""

    bank_name: str = Field(..., description="Bank ID or display name to explain.")


def _safe_log_prediction(**kwargs: Any) -> None:
    try:
        PredictionLog.objects.create(**kwargs)
    except Exception as exc:
        logger.debug("Skipping prediction audit log: %s", exc)


@api.get("/v1/health", tags=["System"])
def health_check(request: HttpRequest) -> dict[str, Any]:
    """Liveness and model registry readiness check."""
    registry = get_registry()
    manifest = registry.get_manifest()
    return {
        "status": "ok" if registry.bank_count > 0 else "degraded",
        "service": "loansathi",
        "version": __version__,
        "bank_models_loaded": registry.bank_count,
        "schema_version": manifest.get("schema_version", "unknown"),
    }


@api.get("/v1/banks", tags=["Metadata"])
def list_banks(
    request: HttpRequest,
    category: str | None = None,
    loan_purpose: str | None = None,
) -> dict[str, Any]:
    """List covered banks with category, product scope, and validation metrics."""
    registry = get_registry()
    banks = registry.list_banks()
    if category:
        banks = [b for b in banks if b["category"].lower() == category.strip().lower()]
    if loan_purpose:
        purpose = loan_purpose.strip()
        banks = [
            b
            for b in banks
            if is_product_eligible(b["supported_loan_types"], purpose, b["identity"])[0]
        ]
    return {"count": len(banks), "banks": banks}


@api.get("/v1/metrics", tags=["Metadata"])
def model_metrics(request: HttpRequest) -> dict[str, Any]:
    """Return aggregate cross-validation, calibration, and benchmark metrics."""
    registry = get_registry()
    summary = registry.get_metrics_summary()
    return {
        "generated_at_utc": summary.get("generated_at_utc"),
        "banks_trained": summary.get("banks_trained", 0),
        "model_family_winners": summary.get("model_family_winners", {}),
        "aggregate_per_bank_metrics": summary.get("aggregate_per_bank_metrics", {}),
        "unified_pooled_benchmark": summary.get("unified_pooled_benchmark", {}),
    }


@api.post("/v1/predict", tags=["Inference"])
def predict(request: HttpRequest, payload: PredictRequest) -> dict[str, Any]:
    """Predict calibrated loan approval probability for one bank or all banks."""
    registry = get_registry()
    app_input = LoanApplicationInput.model_validate(payload.model_dump())

    if payload.bank_name:
        try:
            result = registry.predict_one(
                payload.bank_name,
                app_input,
                include_explanation=payload.include_explanation,
                include_advice=payload.include_advice,
            )
        except KeyError as exc:
            raise HttpError(404, str(exc)) from exc

        _safe_log_prediction(
            source="api",
            mode="single",
            bank_id=result["bank_id"],
            loan_purpose=app_input.loan_purpose,
            foir_pct=result["financial_summary"]["foir_pct"],
            eligible_banks=1 if result["product_eligible"] else 0,
            approved_banks=1 if result["verdict"] == "Approved" else 0,
            top_verdict=result["verdict"],
            latency_ms=result["latency_ms"],
        )
        return {"mode": "single", "result": result}

    result = registry.predict_all(app_input, include_advice=payload.include_advice)
    _safe_log_prediction(
        source="api",
        mode="all",
        bank_id="",
        loan_purpose=app_input.loan_purpose,
        foir_pct=result["financial_summary"]["foir_pct"],
        eligible_banks=result["eligible_banks_count"],
        approved_banks=result["approved_count"],
        top_verdict="Approved" if result["approved_count"] > 0 else "Rejected",
        latency_ms=result["latency_ms"],
    )
    return {"mode": "all", "result": result}


@api.post("/v1/explain", tags=["Explainability"])
def explain_bank(request: HttpRequest, payload: ExplainRequest) -> dict[str, Any]:
    """Return SHAP factor drivers and counterfactual recommendations for a bank."""
    registry = get_registry()
    app_input = LoanApplicationInput.model_validate(payload.model_dump())
    try:
        result = registry.predict_one(
            payload.bank_name,
            app_input,
            include_explanation=True,
            include_advice=True,
        )
    except KeyError as exc:
        raise HttpError(404, str(exc)) from exc
    return result
