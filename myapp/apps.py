"""Django app configuration with startup model preloading."""

from __future__ import annotations

import logging
import sys

from django.apps import AppConfig

logger = logging.getLogger(__name__)

_SKIP_PRELOAD_COMMANDS = {
    "makemigrations",
    "migrate",
    "collectstatic",
    "check",
    "shell",
}


class MyappConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "myapp"

    def ready(self) -> None:
        if any(cmd in sys.argv for cmd in _SKIP_PRELOAD_COMMANDS):
            return
        try:
            from loansathi_ml.registry import get_registry

            get_registry()
        except Exception as exc:
            logger.warning("Startup model preload skipped: %s", exc)
