"""Release verification helpers and documented runtime limits."""

from __future__ import annotations

from pathlib import Path
from typing import Any

__all__ = [
    "DOCUMENTED_LIMITS",
    "documented_limits",
    "release_checklist",
    "collect_release_metadata",
]


DOCUMENTED_LIMITS = [
    "Live Kaggle execution is opt-in and requires explicit user authorization; CI never spends quota.",
    "GPU availability, queue time and session limits depend on Kaggle and are not guaranteed.",
    "Private dataset deletion is best-effort; platform retention and deletion limitations apply.",
    "Remote transcription requires the optional kaggle extra and a configured Kaggle account.",
    "Local CPU inference defaults to int8; CUDA is never silently substituted for CPU.",
    "No real-time streaming, speaker diarization or HTTP API is provided in this release.",
    "Maximum input size and duration are configured locally and enforced before upload.",
]


def documented_limits() -> list[str]:
    return list(DOCUMENTED_LIMITS)


def release_checklist() -> list[dict[str, Any]]:
    return [
        {"id": "offline-install", "description": "poetry install --with dev --all-extras succeeds", "required": True},
        {"id": "offline-tests", "description": "poetry run pytest passes offline", "required": True},
        {"id": "package-build", "description": "poetry build produces sdist and wheel", "required": True},
        {"id": "live-short-gpu", "description": "Authorized short-file GPU transcription succeeds", "required": True},
        {"id": "live-long-audio", "description": "Authorized >=60 minute transcription completes", "required": True},
        {"id": "live-recovery", "description": "Interrupted job resumes without duplicate deployment", "required": True},
        {"id": "live-cancellation", "description": "Cancellation stops only the owned kernel", "required": True},
        {"id": "cleanup-status", "description": "Cleanup status is recorded for success and failure", "required": True},
        {"id": "documented-limits", "description": "Runtime and platform limits are documented", "required": True},
    ]


def collect_release_metadata() -> dict[str, Any]:
    import platform
    import sys

    try:
        import voicedetecthub

        version = getattr(voicedetecthub, "__version__", "1.0.0")
    except Exception:
        version = "1.0.0"
    return {
        "package": "voicedetecthub",
        "version": version,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
