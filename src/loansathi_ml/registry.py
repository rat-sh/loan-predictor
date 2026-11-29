"""Startup-cached Model Registry and Inference Service."""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from loansathi_ml.citizen import build_citizen_shield
from loansathi_ml.config import (
    ARTIFACTS_DIR,
    LoanApplicationInput,
    classify_bank_category,
    is_product_eligible,
)
from loansathi_ml.explain import explain_prediction, generate_counterfactuals
from loansathi_ml.features import compute_financial_summary

logger = logging.getLogger(__name__)


class ModelRegistry:
    """Thread-safe in-memory registry for calibrated bank underwriting models."""

    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.models_dir = self.artifacts_dir / "models"
        self._lock = threading.Lock()
        self._loaded = False
        self._bundles: dict[str, dict[str, Any]] = {}
        self._bank_meta: dict[str, dict[str, Any]] = {}
        self._metrics_summary: dict[str, Any] = {}
        self._manifest: dict[str, Any] = {}

    def load(self, force: bool = False) -> None:
        """Load all model bundles and metadata into memory once."""
        with self._lock:
            if self._loaded and not force:
                return

            t0 = time.perf_counter()
            meta_path = self.artifacts_dir / "bank_metadata.json"
            if meta_path.exists():
                self._bank_meta = json.loads(meta_path.read_text(encoding="utf-8"))

            metrics_path = self.artifacts_dir / "metrics_summary.json"
            if metrics_path.exists():
                self._metrics_summary = json.loads(metrics_path.read_text(encoding="utf-8"))

            manifest_path = self.artifacts_dir / "model_manifest.json"
            if manifest_path.exists():
                self._manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

            self._bundles.clear()
            if self.models_dir.exists():
                for path in sorted(self.models_dir.glob("*.joblib")):
                    bank_id = path.stem
                    self._bundles[bank_id] = joblib.load(path)

            self._loaded = True
            elapsed = round((time.perf_counter() - t0) * 1000, 1)
            logger.info(
                "Loaded %d bank models from %s in %.1f ms",
                len(self._bundles),
                self.models_dir,
                elapsed,
            )

    def ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()

    @property
    def bank_count(self) -> int:
        self.ensure_loaded()
        return len(self._bundles)

    def list_banks(self) -> list[dict[str, Any]]:
        """Return sorted bank directory with metadata and validation metrics."""
        self.ensure_loaded()
        banks: list[dict[str, Any]] = []
        for bank_id in sorted(self._bundles):
            bundle = self._bundles[bank_id]
            meta = self._bank_meta.get(bank_id, {})
            identity = meta.get("identity", "")
            banks.append(
                {
                    "bank_id": bank_id,
                    "display_name": bundle.get("display_name", bank_id.replace("_", " ")),
                    "category": meta.get("category") or classify_bank_category(bank_id, identity),
                    "identity": identity,
                    "supported_loan_types": meta.get("supported_loan_types", []),
                    "is_retail": meta.get("is_retail", True),
                    "historical_approval_rate": meta.get("historical_approval_rate", 0.0),
                    "model_family": bundle.get("model_family", "unknown"),
                    "metrics": bundle.get("metrics", {}),
                }
            )
        return banks

    def resolve_bank_id(self, bank_name_or_id: str) -> str | None:
        """Resolve either 'HDFC_Bank' or 'HDFC Bank' to canonical bank_id."""
        self.ensure_loaded()
        cleaned = bank_name_or_id.strip()
        if cleaned in self._bundles:
            return cleaned
        underscored = cleaned.replace(" ", "_")
        if underscored in self._bundles:
            return underscored
        lowered = cleaned.lower()
        for bid, bundle in self._bundles.items():
            if bid.lower() == lowered or bundle.get("display_name", "").lower() == lowered:
                return bid
        return None

    def get_metrics_summary(self) -> dict[str, Any]:
        self.ensure_loaded()
        return self._metrics_summary

    def get_manifest(self) -> dict[str, Any]:
        self.ensure_loaded()
        return self._manifest

    def predict_one(
        self,
        bank_name_or_id: str,
        payload: LoanApplicationInput,
        include_explanation: bool = True,
        include_advice: bool = False,
    ) -> dict[str, Any]:
        """Predict calibrated approval probability for one bank."""
        self.ensure_loaded()
        t0 = time.perf_counter()
        bank_id = self.resolve_bank_id(bank_name_or_id)
        if bank_id is None:
            raise KeyError(f"Unknown bank: '{bank_name_or_id}'")

        bundle = self._bundles[bank_id]
        meta = self._bank_meta.get(bank_id, {})
        identity = meta.get("identity", "")
        supported_types = meta.get("supported_loan_types", [])
        product_eligible, eligibility_note = is_product_eligible(
            supported_types, payload.loan_purpose, identity
        )

        df_row = pd.DataFrame([payload.to_model_row()])
        prob = float(bundle["calibrated_model"].predict_proba(df_row)[0, 1])
        prob_pct = round(prob * 100.0, 1)
        verdict = "Approved" if prob >= 0.5 else "Rejected"
        metrics = bundle.get("metrics", {})

        financial = compute_financial_summary(
            payload.applicant_income,
            payload.coapplicant_income,
            payload.loan_amount_thousands,
            payload.loan_term_months,
            payload.loan_purpose,
            existing_monthly_emi=payload.existing_monthly_emi,
        )

        result: dict[str, Any] = {
            "bank_id": bank_id,
            "bank": bundle.get("display_name", bank_id.replace("_", " ")),
            "category": meta.get("category") or classify_bank_category(bank_id, identity),
            "identity": identity,
            "supported_loan_types": supported_types,
            "product_eligible": product_eligible,
            "eligibility_note": eligibility_note,
            "verdict": verdict,
            "approval_probability": prob_pct,
            "confidence": round(max(prob, 1.0 - prob) * 100.0, 1),
            "model_family": bundle.get("model_family", "unknown"),
            "roc_auc": round(float(metrics.get("roc_auc", 0.0)) * 100.0, 1),
            "accuracy": round(float(metrics.get("accuracy", 0.0)) * 100.0, 1),
            "f1_macro": round(float(metrics.get("f1_macro", 0.0)) * 100.0, 1),
            "financial_summary": financial,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

        if include_explanation:
            result["explanation"] = explain_prediction(bundle["explain_pipeline"], payload)
        if include_advice:
            result["counterfactuals"] = generate_counterfactuals(self, payload, bank_id=bank_id)
            approved_list = [result] if verdict == "Approved" else []
            rejected_list = [result] if verdict == "Rejected" else []
            result["citizen_shield"] = build_citizen_shield(
                payload, financial, approved_list, rejected_list
            )

        return result

    def predict_all(
        self,
        payload: LoanApplicationInput,
        include_explanation: bool = True,
        include_advice: bool = True,
    ) -> dict[str, Any]:
        """Run calibrated predictions across all loaded banks with product-eligibility routing."""
        self.ensure_loaded()
        t0 = time.perf_counter()
        df_row = pd.DataFrame([payload.to_model_row()])

        financial = compute_financial_summary(
            payload.applicant_income,
            payload.coapplicant_income,
            payload.loan_amount_thousands,
            payload.loan_term_months,
            payload.loan_purpose,
            existing_monthly_emi=payload.existing_monthly_emi,
        )

        eligible_approved: list[dict[str, Any]] = []
        eligible_rejected: list[dict[str, Any]] = []
        not_applicable: list[dict[str, Any]] = []

        for bank_id in sorted(self._bundles):
            bundle = self._bundles[bank_id]
            meta = self._bank_meta.get(bank_id, {})
            identity = meta.get("identity", "")
            supported_types = meta.get("supported_loan_types", [])
            product_eligible, eligibility_note = is_product_eligible(
                supported_types, payload.loan_purpose, identity
            )

            prob = float(bundle["calibrated_model"].predict_proba(df_row)[0, 1])
            prob_pct = round(prob * 100.0, 1)
            verdict = "Approved" if prob >= 0.5 else "Rejected"
            metrics = bundle.get("metrics", {})

            entry = {
                "bank_id": bank_id,
                "bank": bundle.get("display_name", bank_id.replace("_", " ")),
                "category": meta.get("category") or classify_bank_category(bank_id, identity),
                "identity": identity,
                "supported_loan_types": supported_types,
                "product_eligible": product_eligible,
                "eligibility_note": eligibility_note,
                "verdict": verdict,
                "approval_probability": prob_pct,
                "confidence": round(max(prob, 1.0 - prob) * 100.0, 1),
                "model_family": bundle.get("model_family", "unknown"),
                "roc_auc": round(float(metrics.get("roc_auc", 0.0)) * 100.0, 1),
                "accuracy": round(float(metrics.get("accuracy", 0.0)) * 100.0, 1),
                "f1_macro": round(float(metrics.get("f1_macro", 0.0)) * 100.0, 1),
            }

            if not product_eligible:
                not_applicable.append(entry)
            elif verdict == "Approved":
                eligible_approved.append(entry)
            else:
                eligible_rejected.append(entry)

        eligible_approved.sort(key=lambda x: x["approval_probability"], reverse=True)
        eligible_rejected.sort(key=lambda x: x["approval_probability"], reverse=True)
        not_applicable.sort(key=lambda x: x["approval_probability"], reverse=True)

        eligible_total = len(eligible_approved) + len(eligible_rejected)
        eligibility_score = (
            round((len(eligible_approved) / eligible_total) * 100) if eligible_total > 0 else 0
        )

        # Explain top matching bank (or top rejected if none approved)
        top_bank_entry = (
            eligible_approved[0]
            if eligible_approved
            else (eligible_rejected[0] if eligible_rejected else None)
        )
        top_explanation: dict[str, Any] = {}
        if include_explanation and top_bank_entry is not None:
            top_id = top_bank_entry["bank_id"]
            top_explanation = {
                "bank_id": top_id,
                "bank": top_bank_entry["bank"],
                **explain_prediction(self._bundles[top_id]["explain_pipeline"], payload),
            }

        counterfactuals = generate_counterfactuals(self, payload) if include_advice else []
        citizen_shield = (
            build_citizen_shield(payload, financial, eligible_approved, eligible_rejected)
            if include_advice
            else {}
        )

        return {
            "total_banks": len(self._bundles),
            "eligible_banks_count": eligible_total,
            "approved_count": len(eligible_approved),
            "rejected_count": len(eligible_rejected),
            "not_applicable_count": len(not_applicable),
            "eligibility_score": eligibility_score,
            "financial_summary": financial,
            "eligible_approved": eligible_approved,
            "eligible_rejected": eligible_rejected,
            "not_applicable": not_applicable,
            "top_explanation": top_explanation,
            "counterfactuals": counterfactuals,
            "citizen_shield": citizen_shield,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


_default_registry = ModelRegistry()


def get_registry() -> ModelRegistry:
    """Return the process-wide ModelRegistry singleton."""
    _default_registry.ensure_loaded()
    return _default_registry
