"""Database models for anonymized prediction telemetry."""

from __future__ import annotations

import uuid

from django.db import models


class PredictionLog(models.Model):
    """Anonymized audit log for prediction requests (no PII stored)."""

    request_id = models.UUIDField(default=uuid.uuid4, editable=False, unique=True)
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)
    source = models.CharField(max_length=16, default="web")  # web | api
    mode = models.CharField(max_length=16)  # single | all
    bank_id = models.CharField(max_length=80, blank=True, default="")
    loan_purpose = models.CharField(max_length=32)
    foir_pct = models.FloatField(default=0.0)
    eligible_banks = models.PositiveIntegerField(default=0)
    approved_banks = models.PositiveIntegerField(default=0)
    top_verdict = models.CharField(max_length=16, blank=True, default="")
    latency_ms = models.FloatField(default=0.0)

    class Meta:
        ordering = ["-created_at"]
        verbose_name = "Prediction Log"
        verbose_name_plural = "Prediction Logs"

    def __str__(self) -> str:
        return f"{self.mode} | {self.loan_purpose} | {self.approved_banks}/{self.eligible_banks} ({self.latency_ms:.1f}ms)"
