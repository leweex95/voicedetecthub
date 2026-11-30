"""Local job manifest persistence. Manifests never contain transcript text."""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path

from .errors import ConfigurationError, RequestValidationError
from .schemas import (
    ArtifactSpec,
    Backend,
    CleanupStatus,
    JobManifest,
    JobState,
    WhisperModel,
    utc_now,
)

_JOB_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
_SECRET_PATTERNS = (
    re.compile(r"(?i)(KAGGLE_KEY|KAGGLE_USERNAME|HF_TOKEN|API_KEY|TOKEN|PASSWORD)\s*[=:]\s*[^\s,;]+"),
    re.compile(r"(?i)(Authorization\s*:\s*)(Bearer\s+)?[^\s]+"),
    re.compile(r"(?i)(https?://[^\s?]+)\?[^\s]+"),
)
_WINDOWS_HOME = re.compile(r"(?i)[A-Z]:\\Users\\[^\\\s]+")
_POSIX_HOME = re.compile(r"/(?:home|Users)/[^/\s]+")


def sanitize_message(message: str, *, max_length: int = 2000) -> str:
    """Redact credentials, query strings and user-home paths from diagnostics."""
    cleaned = str(message).replace("\x00", "")
    for pattern in _SECRET_PATTERNS:
        cleaned = pattern.sub(lambda match: match.group(1) + "=<redacted>", cleaned)
    cleaned = _WINDOWS_HOME.sub("<home>", cleaned)
    cleaned = _POSIX_HOME.sub("<home>", cleaned)
    cleaned = "".join(char for char in cleaned if char == "\n" or char == "\t" or ord(char) >= 32)
    return cleaned[:max_length]


def new_manifest(
    *,
    job_id: str,
    request_fingerprint: str,
    input_sha256: str,
    input_size_bytes: int,
    backend: Backend,
    model: WhisperModel,
    expected_artifacts: list[ArtifactSpec] | None = None,
) -> JobManifest:
    return JobManifest(
        job_id=job_id,
        request_fingerprint=request_fingerprint,
        input_sha256=input_sha256,
        input_size_bytes=input_size_bytes,
        backend=backend,
        model=model,
        expected_artifacts=expected_artifacts or [],
        cleanup_status=CleanupStatus.NOT_REQUESTED,
    )


class JobStore:
    """Atomic JSON manifest store rooted at ``settings.jobs_dir``."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root).expanduser()

    def job_dir(self, job_id: str) -> Path:
        if not _JOB_ID.fullmatch(job_id):
            raise RequestValidationError(f"Invalid job_id: {job_id!r}")
        return self.root / job_id

    def manifest_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "manifest.json"

    def save(self, manifest: JobManifest) -> Path:
        directory = self.job_dir(manifest.job_id)
        directory.mkdir(parents=True, exist_ok=True)
        destination = self.manifest_path(manifest.job_id)
        payload = manifest.model_dump(mode="json")
        content = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=directory,
                prefix=".manifest.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temp_path = Path(handle.name)
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, destination)
            return destination
        except OSError as exc:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
            raise ConfigurationError(f"Failed to persist job manifest: {exc}") from exc

    def load(self, job_id: str) -> JobManifest:
        path = self.manifest_path(job_id)
        if not path.is_file():
            raise RequestValidationError(f"Job manifest not found: {job_id}")
        try:
            return JobManifest.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RequestValidationError(f"Invalid job manifest for {job_id}: {exc}") from exc

    def transition(
        self,
        job_id: str,
        state: JobState,
        *,
        error: str | None = None,
        **updates: object,
    ) -> JobManifest:
        manifest = self.load(job_id)
        if updates:
            manifest = manifest.model_copy(update=updates)
        manifest = manifest.transition(state, error=sanitize_message(error) if error else None)
        self.save(manifest)
        return manifest

    def mark_cleanup(self, job_id: str, status: CleanupStatus) -> JobManifest:
        manifest = self.load(job_id)
        manifest = manifest.model_copy(update={"cleanup_status": status, "updated_at": utc_now()})
        self.save(manifest)
        return manifest

    def list_jobs(self) -> list[JobManifest]:
        if not self.root.is_dir():
            return []
        manifests: list[JobManifest] = []
        for child in sorted(self.root.iterdir()):
            if not child.is_dir() or not _JOB_ID.fullmatch(child.name):
                continue
            try:
                manifests.append(self.load(child.name))
            except RequestValidationError:
                continue
        return manifests
