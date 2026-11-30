"""Kaggle execution backend.

Generic transport is delegated to ``kaggle-gpu-connector``. VoiceDetectHub owns
media validation, staging, request rendering, result validation and cleanup.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
import uuid
from pathlib import Path

from ..audio import MediaInfo, probe_media, sha256_file
from ..config import Settings
from ..errors import (
    ArtifactError,
    VoiceDetectHubError,
    ArtifactHashMismatchError,
    PollingError,
    RemoteBackendError,
    StagingError,
    StaleArtifactError,
    SubmissionError,
)
from ..jobs import JobStore, new_manifest, sanitize_message
from ..schemas import (
    Backend,
    CleanupStatus,
    JobState,
    RuntimeInfo,
    TimingMetadata,
    TranscriptionRequest,
    TranscriptionResult,
    WhisperModel,
    utc_now,
)
from ..staging import stage_private_input

try:  # pragma: no cover - optional dependency
    from kaggle_connector import JobManager, get_kaggle_username
    from kaggle_connector.jobs import Accelerator
except Exception as exc:  # pragma: no cover
    JobManager = None  # type: ignore[assignment]
    get_kaggle_username = None  # type: ignore[assignment]
    Accelerator = None  # type: ignore[assignment]
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None

try:  # pragma: no cover - optional dependency
    from kaggle_connector.errors import KaggleJobError, KernelQueuedTimeout
except Exception:  # pragma: no cover
    KaggleJobError = None  # type: ignore[assignment]
    KernelQueuedTimeout = None  # type: ignore[assignment]


def _load_runner_template() -> str:
    template_path = Path(__file__).resolve().parents[1] / "runners" / "whisper_kaggle.py"
    template = template_path.read_text(encoding="utf-8")
    marker = "REQUEST_JSON = None"
    if marker not in template:
        raise RemoteBackendError("Kaggle runner template is missing its request payload marker.")
    return template


class KaggleBackend:
    name = "kaggle"

    def transcribe(
        self,
        audio_path: Path,
        request: TranscriptionRequest,
        *,
        job_id: str,
        media: MediaInfo,
        source_sha256: str,
        settings: Settings | None = None,
    ) -> TranscriptionResult:
        if JobManager is None or get_kaggle_username is None or Accelerator is None:
            raise RemoteBackendError(
                "Kaggle support is optional. Install voicedetecthub with its kaggle extra.",
                hint="pip install 'voicedetecthub[kaggle]'",
            ) from _IMPORT_ERROR

        settings = settings or Settings.from_env()
        store = JobStore(settings.jobs_dir)
        run_nonce = uuid.uuid4().hex
        kernel_id = f"{get_kaggle_username()}/{settings.kernel_prefix}-{job_id[:12]}"

        # Stage input first so the request can carry its immutable hash.
        work_dir = Path(tempfile.mkdtemp(prefix="vdh-kaggle-"))
        staged = stage_private_input(audio_path, settings, job_id=job_id, work_dir=work_dir)

        template = _load_runner_template()
        payload = {
            "job_id": job_id,
            "run_nonce": run_nonce,
            "model": request.resolved_model.value,
            "language": request.language,
            "beam_size": request.beam_size,
            "vad_filter": request.vad_filter,
            "word_timestamps": request.word_timestamps,
            "input_filename": staged.input_filename,
            "input_sha256": staged.input_sha256,
        }
        runner_code = template.replace(
            "REQUEST_JSON = None",
            "REQUEST_JSON = " + repr(json.dumps(payload)),
            1,
        )

        manifest = new_manifest(
            job_id=job_id,
            request_fingerprint=request.request_fingerprint(source_sha256),
            input_sha256=source_sha256,
            input_size_bytes=media.size_bytes,
            backend=Backend.KAGGLE,
            model=request.resolved_model,
        )
        store.save(manifest)

        job_manager = JobManager(kernel_id)
        deployed = False
        try:
            manifest = store.transition(
                job_id,
                JobState.STAGING,
                kernel_id=kernel_id,
                run_nonce=run_nonce,
                staged_dataset=staged.dataset_id,
            )
            job_manager.kernel_id = kernel_id
            job_manager.create_metadata(
                dest_dir=str(work_dir),
                kernel_id=kernel_id,
                code_file="runner.ipynb",
                accelerator=Accelerator.NVIDIA_T4_X2.value,
                dataset_sources=[staged.dataset_id],
                enable_gpu=True,
                enable_internet=True,
            )
            (work_dir / "runner.py").write_text(runner_code, encoding="utf-8")
            job_manager.python_to_notebook(str(work_dir / "runner.py"), str(work_dir / "runner.ipynb"))

            manifest = manifest.transition(JobState.QUEUED)
            store.save(manifest)
            deployed = job_manager.deploy(
                str(work_dir),
                wait=True,
                max_concurrent=2,
                timeout_min=10,
                kernel_id=kernel_id,
                accelerator=Accelerator.NVIDIA_T4_X2,
                dataset_sources=[staged.dataset_id],
                enable_gpu=True,
                enable_internet=True,
            )
            if not deployed:
                raise SubmissionError("Kaggle did not accept the kernel push.")

            manifest = store.transition(job_id, JobState.RUNNING)
            store.save(manifest)

            try:
                status = job_manager.wait_until_complete(
                    poll_interval_seconds=settings.poll_interval_seconds,
                    queued_timeout_seconds=settings.queued_timeout_seconds,
                    unknown_timeout_seconds=120,
                )
            except Exception as exc:
                if KaggleJobError is not None and isinstance(exc, KaggleJobError):
                    raise PollingError(f"Kaggle kernel polling failed: {exc}") from exc
                if "Timeout" in type(exc).__name__ or "Timeout" in str(exc):
                    raise PollingError(f"Kaggle kernel polling timed out: {exc}") from exc
                raise
            if str(status).lower() != "complete":
                raise PollingError(f"Kaggle kernel finished with status: {status}")

            manifest = store.transition(job_id, JobState.RETRIEVING)
            store.save(manifest)

            output_dir = work_dir / "output"
            output_dir.mkdir(parents=True, exist_ok=True)
            result_path = job_manager.download_output("voicedetecthub_result.json", str(output_dir))
            completion_path = job_manager.download_output("voicedetecthub_completion.json", str(output_dir))

            completion = json.loads(completion_path.read_text(encoding="utf-8"))
            if completion.get("job_id") != job_id:
                raise StaleArtifactError("Completion manifest job_id does not match.")
            if completion.get("run_nonce") != run_nonce:
                raise StaleArtifactError("Completion manifest run_nonce does not match.")
            result_bytes = result_path.read_bytes()
            result_hash = hashlib.sha256(result_bytes).hexdigest()
            if completion.get("result_sha256") != result_hash:
                raise ArtifactHashMismatchError("Result hash does not match completion manifest.")

            result_payload = json.loads(result_bytes.decode("utf-8"))
            if result_payload.get("job_id") != job_id:
                raise StaleArtifactError("Result job_id does not match.")
            if result_payload.get("run_nonce") != run_nonce:
                raise StaleArtifactError("Result run_nonce does not match.")
            if result_payload.get("input_sha256") != staged.input_sha256:
                raise ArtifactHashMismatchError("Staged input hash does not match remote result.")

            result = _build_result(result_payload, source_sha256, media, job_id, request)
            manifest = store.transition(job_id, JobState.SUCCEEDED)
            store.save(manifest)
            store.mark_cleanup(job_id, CleanupStatus.COMPLETE if _cleanup(settings, job_manager, staged) else CleanupStatus.FAILED)
            return result
        except Exception as exc:
            is_known = isinstance(exc, VoiceDetectHubError)
            sanitized = sanitize_message(str(exc)) if not is_known else sanitize_message(str(exc))
            try:
                manifest = store.load(job_id)
                if manifest.state not in {JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED}:
                    manifest = manifest.transition(JobState.FAILED, error=sanitized)
                    store.save(manifest)
            except Exception:
                pass
            cancel_ok = True
            if deployed:
                try:
                    job_manager.cancel()
                except Exception:
                    cancel_ok = False
            dataset_ok = True
            if not getattr(settings, "keep_remote_dataset", False):
                try:
                    from kaggle import api as kaggle_api

                    kaggle_api.dataset_delete(get_kaggle_username(), staged.dataset_slug, no_confirm=True)
                except Exception:
                    dataset_ok = False
            cleanup_ok = cancel_ok and (getattr(settings, "keep_remote_dataset", False) or dataset_ok)
            try:
                store.mark_cleanup(job_id, CleanupStatus.COMPLETE if cleanup_ok else CleanupStatus.FAILED)
            except Exception:
                pass
            if is_known:
                raise
            raise RemoteBackendError(
                f"Kaggle transcription failed: {sanitized}",
                hint="Inspect the Kaggle kernel logs and verify GPU, dataset attachment and dependency installation.",
            ) from exc


def _cleanup(settings: Settings, job_manager: JobManager, staged: object) -> bool:
    success = True
    try:
        job_manager.cancel()
    except Exception:
        success = False
    if not getattr(settings, "keep_remote_dataset", False):
        try:
            from kaggle import api as kaggle_api

            kaggle_api.dataset_delete(get_kaggle_username(), staged.dataset_slug, no_confirm=True)
        except Exception:
            success = False
    return success


def _build_result(
    payload: dict,
    source_sha256: str,
    media: MediaInfo,
    job_id: str,
    request: TranscriptionRequest,
) -> TranscriptionResult:
    runtime_payload = payload.get("runtime") or {}
    timing_payload = payload.get("timing") or {}
    segments = []
    for item in payload.get("segments") or []:
        from ..schemas import Segment, SegmentWord

        words = [
            SegmentWord(
                text=word["text"],
                start_seconds=float(word["start_seconds"]),
                end_seconds=float(word["end_seconds"]),
                probability=word.get("probability"),
            )
            for word in item.get("words") or []
        ]
        segments.append(
            Segment(
                id=int(item["id"]),
                start_seconds=float(item["start_seconds"]),
                end_seconds=float(item["end_seconds"]),
                text=item.get("text", ""),
                words=words,
            )
        )

    runtime = RuntimeInfo(
        python_version=runtime_payload.get("python_version", "unknown"),
        platform=runtime_payload.get("platform", "kaggle"),
        device="cuda",
        compute_type=runtime_payload.get("compute_type", "float16"),
        faster_whisper_version=runtime_payload.get("faster_whisper_version"),
        ctranslate2_version=None,
        gpu_name=runtime_payload.get("gpu_name"),
        cuda_version=runtime_payload.get("cuda_version"),
    )
    timing = TimingMetadata(
        total_seconds=float(timing_payload.get("total_seconds", 0.0)),
        model_load_seconds=float(timing_payload.get("model_load_seconds", 0.0)),
        inference_seconds=float(timing_payload.get("inference_seconds", 0.0)),
        upload_seconds=None,
        queue_seconds=None,
        download_seconds=None,
    )
    warnings = list(payload.get("warnings") or [])
    if not payload.get("text"):
        if not warnings:
            warnings.append("No speech detected; the transcript is empty.")

    return TranscriptionResult(
        job_id=job_id,
        backend=Backend.KAGGLE,
        model=request.resolved_model,
        task=request.task,
        source_name=media.path.name,
        source_sha256=source_sha256,
        source_size_bytes=media.size_bytes,
        duration_seconds=float(payload.get("duration_seconds") or media.duration_seconds),
        detected_language=payload.get("detected_language"),
        language_probability=payload.get("language_probability"),
        segments=segments,
        text=payload.get("text", ""),
        warnings=warnings,
        runtime=runtime,
        timing=timing,
    )
