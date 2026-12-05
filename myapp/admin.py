"""Django admin registration for anonymized telemetry."""

from django.contrib import admin

from myapp.models import PredictionLog


@admin.register(PredictionLog)
class PredictionLogAdmin(admin.ModelAdmin):
    list_display = (
        "created_at",
        "source",
        "mode",
        "bank_id",
        "loan_purpose",
        "foir_pct",
        "approved_banks",
        "eligible_banks",
        "top_verdict",
        "latency_ms",
    )
    list_filter = ("source", "mode", "loan_purpose", "top_verdict")
    readonly_fields = ("request_id", "created_at")
