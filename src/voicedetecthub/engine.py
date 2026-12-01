"""Public transcription entry point and backend dispatch."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from .audio import MediaInfo, probe_media, sha256_file
from .backends.kaggle import KaggleBackend
from .backends.local import LocalBackend
from .config import Settings
from .errors import RemoteBackendError
from .schemas import Backend, TranscriptionRequest, TranscriptionResult


def transcribe(
    request: TranscriptionRequest,
    *,
    settings: Settings | None = None,
    job_id: str | None = None,
) -> TranscriptionResult:
    """Validate media and transcribe it on the explicitly selected backend.

    No automatic GPU-to-CPU or Kaggle-to-local fallback is performed.
    """
    settings = settings or Settings.from_env()
    resolved_model = settings.resolve_model(request.backend, request.model)
    if request.model != resolved_model:
        request = request.model_copy(update={"model": resolved_model})

    media = probe_media(
        request.input,
        max_bytes=settings.max_input_bytes,
        max_duration_seconds=settings.max_duration_seconds,
    )
    source_sha256 = sha256_file(media.path)
    job_id = job_id or uuid.uuid4().hex

    if request.backend is Backend.LOCAL:
        backend = LocalBackend()
    elif request.backend is Backend.KAGGLE:
        backend = KaggleBackend()
    else:  # pragma: no cover - enum validation prevents this
        raise RemoteBackendError(f"Unknown backend: {request.backend}")

    return backend.transcribe(
        Path(media.path),
        request,
        job_id=job_id,
        media=media,
        source_sha256=source_sha256,
        settings=settings,
    )


def resume_transcription(
    job_id: str,
    *,
    settings: Settings | None = None,
    request: TranscriptionRequest | None = None,
    media: MediaInfo | None = None,
    source_sha256: str | None = None,
) -> TranscriptionResult:
    settings = settings or Settings.from_env()
    return KaggleBackend().resume(
        job_id,
        settings=settings,
        request=request,
        media=media,
        source_sha256=source_sha256,
    )


def cancel_transcription(job_id: str, *, settings: Settings | None = None) -> bool:
    settings = settings or Settings.from_env()
    return KaggleBackend().cancel(job_id, settings=settings)


def transcribe_batch(*args, **kwargs):
    from .batch import transcribe_batch as _transcribe_batch

    return _transcribe_batch(*args, **kwargs)


batch_transcribe = transcribe_batch
run_batch = transcribe_batch
transcribe_files = transcribe_batch

