"""Integration tests for Django web views and Django Ninja REST API."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import joblib
import pytest
from django.test import Client
from tests.test_pipeline import _make_synthetic_bank_df

from loansathi_ml.registry import ModelRegistry
from loansathi_ml.train import train_single_bank


@pytest.fixture()
def mock_registry(tmp_path: Path) -> ModelRegistry:
    df = _make_synthetic_bank_df(n=150, seed=7)
    retail_meta = {
        "bank_id": "SBI",
        "display_name": "SBI",
        "category": "public",
        "identity": "Public bank — all retail loans",
        "supported_loan_types": ["Home", "Personal", "Vehicle"],
        "is_retail": True,
        "historical_approval_rate": 0.72,
    }
    corp_meta = {
        "bank_id": "JP_Morgan_India",
        "display_name": "JP Morgan India",
        "category": "foreign",
        "identity": "Foreign bank — pure institutional/corporate, no retail loans",
        "supported_loan_types": ["HighBusiness"],
        "is_retail": False,
        "historical_approval_rate": 0.45,
    }
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)

    for bid, meta in [("SBI", retail_meta), ("JP_Morgan_India", corp_meta)]:
        bundle, _ = train_single_bank(bid, df, meta, cv_folds=3)
        joblib.dump(bundle, models_dir / f"{bid}.joblib")

    (tmp_path / "bank_metadata.json").write_text(
        json.dumps({"SBI": retail_meta, "JP_Morgan_India": corp_meta}), encoding="utf-8"
    )
    (tmp_path / "model_manifest.json").write_text(
        json.dumps({"schema_version": "2.0.0", "bank_count": 2}), encoding="utf-8"
    )
    (tmp_path / "metrics_summary.json").write_text(
        json.dumps(
            {
                "banks_trained": 2,
                "aggregate_per_bank_metrics": {"mean_roc_auc": 0.9, "mean_accuracy": 0.85},
                "model_family_winners": {"random_forest": 2},
                "unified_pooled_benchmark": {"roc_auc": 0.88},
            }
        ),
        encoding="utf-8",
    )

    reg = ModelRegistry(artifacts_dir=tmp_path)
    reg.load()
    return reg


@pytest.mark.django_db
def test_web_views_and_validation(mock_registry: ModelRegistry) -> None:
    client = Client()
    with (
        patch("myapp.views.get_registry", return_value=mock_registry),
        patch("myapp.api.get_registry", return_value=mock_registry),
    ):
        assert client.get("/").status_code == 200
        assert client.get("/loan/").status_code == 200
        assert client.get("/result/").status_code == 302
        assert client.get("/health/").json()["bank_models_loaded"] == 2

        # Empty numeric input must return 400 validation page, never 500
        bad_resp = client.post(
            "/result/",
            {
                "applicant_income": "",
                "loan_amount": "",
                "loan_purpose": "Home",
                "predict_all": "1",
            },
        )
        assert bad_resp.status_code == 400

        # Valid all-banks check separates corporate JP Morgan from eligible SBI
        ok_resp = client.post(
            "/result/",
            {
                "gender": "Male",
                "married": "Yes",
                "dependents": "0",
                "education": "Graduate",
                "self_employed": "No",
                "property_area": "Urban",
                "loan_purpose": "Home",
                "applicant_income": "75,000",
                "coapplicant_income": "0",
                "existing_monthly_emi": "5,000",
                "loan_amount": "",
                "loan_amount_inr": "12,00,000",
                "loan_term": "240",
                "credit_history": "1.0",
                "cibil_score": "770",
                "predict_all": "1",
            },
        )
        assert ok_resp.status_code == 200
        html = ok_resp.content.decode("utf-8")
        assert "SBI" in html
        assert "JP Morgan India" in html
        assert "Outside Product Scope" in html
        assert "Key Facts Statement" in html
        assert "Loan Terms &amp; Conditions Decoded" in html
        assert "5 Smart Questions to Ask the Bank Officer" in html
        assert "75,000" in html


@pytest.mark.django_db
def test_rest_api_endpoints(mock_registry: ModelRegistry) -> None:
    client = Client()
    with patch("myapp.api.get_registry", return_value=mock_registry):
        health = client.get("/api/v1/health")
        assert health.status_code == 200
        assert health.json()["bank_models_loaded"] == 2

        banks = client.get("/api/v1/banks?category=public")
        assert banks.status_code == 200
        assert banks.json()["count"] == 1

        payload = {
            "gender": "Female",
            "married": "No",
            "dependents": "0",
            "education": "Graduate",
            "self_employed": "No",
            "property_area": "Urban",
            "loan_purpose": "Home",
            "applicant_income": 80000,
            "coapplicant_income": 0,
            "loan_amount_thousands": 1000,
            "loan_term_months": 240,
            "credit_history": 1.0,
        }
        all_pred = client.post("/api/v1/predict", data=json.dumps(payload), content_type="application/json")
        assert all_pred.status_code == 200
        body = all_pred.json()
        assert body["mode"] == "all"
        assert body["result"]["eligible_banks_count"] == 1
        assert body["result"]["not_applicable_count"] == 1

        single_pred = client.post(
            "/api/v1/predict",
            data=json.dumps({**payload, "bank_name": "SBI"}),
            content_type="application/json",
        )
        assert single_pred.status_code == 200
        assert single_pred.json()["result"]["bank_id"] == "SBI"

        explain_resp = client.post(
            "/api/v1/explain",
            data=json.dumps({**payload, "bank_name": "SBI"}),
            content_type="application/json",
        )
        assert explain_resp.status_code == 200
        assert "explanation" in explain_resp.json()
        assert "citizen_shield" in explain_resp.json()

        unknown = client.post(
            "/api/v1/predict",
            data=json.dumps({**payload, "bank_name": "NonExistentBank"}),
            content_type="application/json",
        )
        assert unknown.status_code == 404
