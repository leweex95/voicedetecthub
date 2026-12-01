"""Batch transcription orchestration and manifests."""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any

from .audio import probe_media, sha256_file
from .config import Settings
from .engine import transcribe
from .jobs import sanitize_message
from .schemas import (
    Backend,
    BatchManifest,
    BatchResult,
    FileOutcome,
    FileOutcomeStatus,
    TranscriptionRequest,
    TranscriptionResult,
    WhisperModel,
    utc_now,
)
from .utils.logger import get_logger

logger = get_logger(__name__)


def _request_from_input(
    item,
    *,
    settings,
    backend,
    model,
    language,
    beam_size,
    vad_filter,
    word_timestamps,
    device,
):
    if isinstance(item, TranscriptionRequest):
        request = item.model_copy(deep=True)
        path = Path(request.input)
        return path, request

    path = Path(item)
    resolved_backend = backend if backend is not None else settings.default_backend
    request = TranscriptionRequest(
        input=path,
        backend=resolved_backend,
        model=model,
        language=language,
        beam_size=beam_size if beam_size is not None else settings.beam_size,
        vad_filter=settings.vad_filter if vad_filter is None else vad_filter,
        word_timestamps=settings.word_timestamps if word_timestamps is None else word_timestamps,
        device=device if device is not None else settings.device,
    )
    return path, request


def _persist_batch_manifest(settings, manifest):
    directory = settings.jobs_dir / "batches"
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"{manifest.batch_id}.json"
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=directory,
            prefix=".batch.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            handle.write(json.dumps(manifest.model_dump(mode="json"), ensure_ascii=False, indent=2, sort_keys=True))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, destination)
    except OSError:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def transcribe_batch(
    inputs,
    *,
    settings=None,
    backend=None,
    model=None,
    language=None,
    beam_size=None,
    vad_filter=None,
    word_timestamps=None,
    device=None,
    batch_id=None,
    continue_on_error=True,
):
    settings = settings or Settings.from_env()
    batch_id = batch_id or uuid.uuid4().hex
    resolved_backend = backend if backend is not None else settings.default_backend

    prepared = []
    for item in inputs:
        path, request = _request_from_input(
            item,
            settings=settings,
            backend=backend,
            model=model,
            language=language,
            beam_size=beam_size,
            vad_filter=vad_filter,
            word_timestamps=word_timestamps,
            device=device,
        )
        prepared.append({"path": path, "request": request})

    outcomes = []

    if resolved_backend is Backend.LOCAL:
        from .backends.local import LocalBackend
        from .providers.whisper import FasterWhisperProvider
        from .providers.base import TranscriptionContext
        from .schemas import Device

        backend_instance = LocalBackend()
        groups = {}
        for item in prepared:
            request = item["request"]
            resolved_model = settings.resolve_model(request.backend, request.model)
            if request.model != resolved_model:
                request = request.model_copy(update={"model": resolved_model})
                item["request"] = request
            key = (resolved_model, request.device.value)
            groups.setdefault(key, []).append(item)

        for key, group_items in groups.items():
            model_name, device_name = key
            device_enum = Device(device_name)
            provider = FasterWhisperProvider(model_name, device_enum)
            try:
                for item in group_items:
                    request = item["request"]
                    path = item["path"]
                    try:
                        media = probe_media(
                            path,
                            max_bytes=settings.max_input_bytes,
                            max_duration_seconds=settings.max_duration_seconds,
                        )
                        source_sha256 = sha256_file(media.path)
                        job_id = uuid.uuid4().hex
                        result = provider.transcribe(
                            Path(media.path),
                            request,
                            TranscriptionContext(job_id=job_id, media=media, source_sha256=source_sha256),
                        )
                        outcomes.append(
                            FileOutcome(
                                input=str(path),
                                job_id=job_id,
                                status=FileOutcomeStatus.SUCCEEDED,
                                result=result,
                                duration_seconds=result.duration_seconds,
                            )
                        )
                    except Exception as exc:
                        outcomes.append(
                            FileOutcome(
                                input=str(path),
                                job_id=uuid.uuid4().hex,
                                status=FileOutcomeStatus.FAILED,
                                error=sanitize_message(str(exc)),
                            )
                        )
                        if not continue_on_error:
                            break
            finally:
                provider.unload()
            if not continue_on_error and any(o.status is FileOutcomeStatus.FAILED for o in outcomes):
                break
    else:
        for item in prepared:
            path = item["path"]
            request = item["request"]
            try:
                result = transcribe(request, settings=settings)
                outcomes.append(
                    FileOutcome(
                        input=str(path),
                        job_id=result.job_id,
                        status=FileOutcomeStatus.SUCCEEDED,
                        result=result,
                        duration_seconds=result.duration_seconds,
                    )
                )
            except Exception as exc:
                outcomes.append(
                    FileOutcome(
                        input=str(path),
                        job_id=uuid.uuid4().hex,
                        status=FileOutcomeStatus.FAILED,
                        error=sanitize_message(str(exc)),
                    )
                )
                if not continue_on_error:
                    break

    order = {str(item["path"]): index for index, item in enumerate(prepared)}
    indexed_outcomes = []
    used = set()
    for outcome in outcomes:
        idx = order.get(outcome.input)
        if idx is None or idx in used:
            idx = len(prepared) + len(indexed_outcomes)
        used.add(idx)
        indexed_outcomes.append((idx, outcome))
    indexed_outcomes.sort(key=lambda pair: pair[0])
    outcomes = [outcome for _, outcome in indexed_outcomes]

    result = BatchResult(batch_id=batch_id, backend=resolved_backend, outcomes=outcomes)
    manifest = BatchManifest(
        batch_id=batch_id,
        backend=resolved_backend,
        outcomes=[outcome.model_copy(update={"result": None}) for outcome in outcomes],
    )
    _persist_batch_manifest(settings, manifest)
    return result


batch_transcribe = transcribe_batch
run_batch = transcribe_batch
transcribe_files = transcribe_batch
