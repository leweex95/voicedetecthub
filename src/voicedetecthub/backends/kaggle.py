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
except (Exception, SystemExit) as exc:  # pragma: no cover
    JobManager = None  # type: ignore[assignment]
    get_kaggle_username = None  # type: ignore[assignment]
    Accelerator = None  # type: ignore[assignment]
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None

try:  # pragma: no cover - optional dependency
    from kaggle_connector.errors import KaggleJobError, KernelQueuedTimeout
except (Exception, SystemExit):  # pragma: no cover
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

    def _optional_dependency_error(self) -> None:
        if JobManager is None or get_kaggle_username is None or Accelerator is None:
            raise RemoteBackendError(
                "Kaggle support is optional. Install voicedetecthub with its kaggle extra.",
                hint="pip install 'voicedetecthub[kaggle]'",
            ) from _IMPORT_ERROR

    def _store(self, settings: Settings) -> JobStore:
        from ..jobs import JobStore

        return JobStore(settings.jobs_dir)

    def _result_path(self, settings: Settings, job_id: str) -> Path:
        return settings.jobs_dir / job_id / "result.json"

    def _persist_result(self, settings: Settings, job_id: str, result: TranscriptionResult) -> None:
        path = self._result_path(settings, job_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(result.model_dump_json(indent=2), encoding="utf-8")

    def _load_result(self, settings: Settings, job_id: str) -> TranscriptionResult | None:
        path = self._result_path(settings, job_id)
        if not path.is_file():
            return None
        try:
            return TranscriptionResult.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _media_from_manifest(self, manifest, fallback_path: Path) -> MediaInfo:
        return MediaInfo(
            path=fallback_path,
            size_bytes=int(manifest.source_size_bytes or 0),
            duration_seconds=float(manifest.source_duration_seconds or 0.0),
            sample_rate=None,
            channels=None,
            codec=None,
            container_format="unknown",
            has_video=False,
        )

    def _is_transient_error(self, exc: Exception) -> bool:
        if isinstance(exc, (PollingError, SubmissionError)):
            return True
        name = type(exc).__name__.lower()
        text = str(exc).lower()
        if "timeout" in name or "timeout" in text:
            return True
        if "busy" in text or "queued" in text or "connection" in text or "temporary" in text:
            return True
        if KernelQueuedTimeout is not None and isinstance(exc, KernelQueuedTimeout):
            return True
        if KaggleJobError is not None and isinstance(exc, KaggleJobError):
            return "quota" not in text and "forbidden" not in text and "unauthorized" not in text
        return False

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
        self._optional_dependency_error()
        settings = settings or Settings.from_env()
        max_attempts = 3
        last_exc = None
        for attempt in range(max_attempts):
            store = self._store(settings)
            existing = None
            try:
                existing = store.load(job_id)
            except Exception:
                existing = None

            try:
                if existing is not None:
                    if existing.state in {JobState.SUCCEEDED}:
                        cached = self._load_result(settings, job_id)
                        if cached is not None:
                            return cached
                    if existing.state not in {JobState.FAILED, JobState.CANCELLED}:
                        return self._resume_transcription(
                            existing,
                            request,
                            media=media,
                            source_sha256=source_sha256,
                            settings=settings,
                            store=store,
                        )

                return self._full_transcription(
                    audio_path,
                    request,
                    job_id=job_id,
                    media=media,
                    source_sha256=source_sha256,
                    settings=settings,
                    store=store,
                )
            except Exception as exc:
                last_exc = exc
                if attempt >= max_attempts - 1 or not self._is_transient_error(exc):
                    raise
                import time
                time.sleep(min(2 ** attempt, 4))
        if last_exc is not None:
            raise last_exc
        raise RemoteBackendError("Kaggle transcription did not complete.")

    def resume(
        self,
        job_id: str,
        *,
        settings: Settings | None = None,
        request: TranscriptionRequest | None = None,
        media: MediaInfo | None = None,
        source_sha256: str | None = None,
    ) -> TranscriptionResult:
        self._optional_dependency_error()
        settings = settings or Settings.from_env()
        store = self._store(settings)
        manifest = store.load(job_id)
        if manifest.state is JobState.SUCCEEDED:
            cached = self._load_result(settings, job_id)
            if cached is not None:
                return cached
        if manifest.state in {JobState.FAILED, JobState.CANCELLED}:
            raise RemoteBackendError(f"Job {job_id} is already terminal: {manifest.state.value}")
        if request is None:
            request = TranscriptionRequest(
                input=Path(manifest.source_name or "input"),
                backend=Backend.KAGGLE,
                model=manifest.model,
                language=None,
            )
        if media is None:
            media = self._media_from_manifest(manifest, Path(manifest.source_name or "input"))
        if source_sha256 is None:
            source_sha256 = manifest.input_sha256
        return self._resume_transcription(
            manifest,
            request,
            media=media,
            source_sha256=source_sha256,
            settings=settings,
            store=store,
        )

    def cancel(
        self,
        job_id: str,
        *,
        settings: Settings | None = None,
    ) -> bool:
        self._optional_dependency_error()
        settings = settings or Settings.from_env()
        store = self._store(settings)
        manifest = store.load(job_id)
        if manifest.state in {JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED}:
            return True

        cancel_ok = True
        if manifest.kernel_id:
            try:
                JobManager(manifest.kernel_id).cancel()
            except (Exception, SystemExit):
                cancel_ok = False

        dataset_ok = True
        if not getattr(settings, "keep_remote_dataset", False) and manifest.staged_dataset:
            try:
                from kaggle import api as kaggle_api

                username, slug = manifest.staged_dataset.split("/", 1)
                kaggle_api.dataset_delete(username, slug, no_confirm=True)
            except (Exception, SystemExit):
                dataset_ok = False

        cleanup_ok = cancel_ok and (getattr(settings, "keep_remote_dataset", False) or dataset_ok or manifest.staged_dataset is None)
        try:
            if manifest.state not in {JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED}:
                store.transition(job_id, JobState.CANCELLED)
        except Exception:
            pass
        try:
            store.mark_cleanup(job_id, CleanupStatus.COMPLETE if cleanup_ok else CleanupStatus.FAILED)
        except Exception:
            pass
        return cancel_ok

    def _full_transcription(
        self,
        audio_path: Path,
        request: TranscriptionRequest,
        *,
        job_id: str,
        media: MediaInfo,
        source_sha256: str,
        settings: Settings,
        store: JobStore,
    ) -> TranscriptionResult:
        run_nonce = uuid.uuid4().hex
        kernel_id = f"{get_kaggle_username()}/{settings.kernel_prefix}-{job_id[:12]}"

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
                staged_input_filename=staged.input_filename,
                staged_input_sha256=staged.input_sha256,
                source_name=media.path.name,
                source_size_bytes=media.size_bytes,
                source_duration_seconds=media.duration_seconds,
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

            result = self._poll_and_retrieve(
                job_id=job_id,
                run_nonce=run_nonce,
                kernel_id=kernel_id,
                staged=staged,
                media=media,
                source_sha256=source_sha256,
                request=request,
                settings=settings,
                store=store,
                job_manager=job_manager,
                work_dir=work_dir,
                deployed=deployed,
            )
            return result
        except Exception as exc:
            return self._handle_failure(
                exc,
                job_id=job_id,
                settings=settings,
                store=store,
                job_manager=job_manager,
                staged=staged,
                deployed=deployed,
            )

    def _resume_transcription(
        self,
        manifest,
        request: TranscriptionRequest,
        *,
        media: MediaInfo,
        source_sha256: str,
        settings: Settings,
        store: JobStore,
    ) -> TranscriptionResult:
        job_id = manifest.job_id
        run_nonce = manifest.run_nonce
        kernel_id = manifest.kernel_id
        staged_dataset = manifest.staged_dataset
        staged_filename = manifest.staged_input_filename
        staged_hash = manifest.staged_input_sha256

        if not run_nonce or not kernel_id or not staged_dataset or not staged_filename or not staged_hash:
            raise RemoteBackendError(f"Job {job_id} cannot be resumed because its manifest is incomplete.")

        username, slug = staged_dataset.split("/", 1)
        staged = type("StagedInput", (), {})()
        staged.dataset_id = staged_dataset
        staged.dataset_slug = slug
        staged.input_filename = staged_filename
        staged.input_sha256 = staged_hash
        staged.input_size_bytes = manifest.source_size_bytes or media.size_bytes
        staged.work_dir = Path(tempfile.mkdtemp(prefix="vdh-kaggle-resume-"))

        job_manager = JobManager(kernel_id)
        job_manager.kernel_id = kernel_id

        # Move the manifest into a running state when needed.
        try:
            if manifest.state is JobState.VALIDATED:
                store.transition(job_id, JobState.STAGING)
            if store.load(job_id).state is JobState.STAGING:
                store.transition(job_id, JobState.QUEUED)
            if store.load(job_id).state is JobState.QUEUED:
                store.transition(job_id, JobState.RUNNING)
        except Exception:
            pass

        try:
            result = self._poll_and_retrieve(
                job_id=job_id,
                run_nonce=run_nonce,
                kernel_id=kernel_id,
                staged=staged,
                media=media if media.duration_seconds > 0 else self._media_from_manifest(manifest, Path(media.path)),
                source_sha256=source_sha256,
                request=request,
                settings=settings,
                store=store,
                job_manager=job_manager,
                work_dir=staged.work_dir,
                deployed=True,
            )
            return result
        except Exception as exc:
            return self._handle_failure(
                exc,
                job_id=job_id,
                settings=settings,
                store=store,
                job_manager=job_manager,
                staged=staged,
                deployed=True,
            )

    def _poll_and_retrieve(
        self,
        *,
        job_id: str,
        run_nonce: str,
        kernel_id: str,
        staged: object,
        media: MediaInfo,
        source_sha256: str,
        request: TranscriptionRequest,
        settings: Settings,
        store: JobStore,
        job_manager: JobManager,
        work_dir: Path,
        deployed: bool,
    ) -> TranscriptionResult:
        try:
            manifest = store.load(job_id)
            if manifest.state not in {JobState.RETRIEVING}:
                manifest = store.transition(job_id, JobState.RUNNING)
                store.save(manifest)
        except Exception:
            pass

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

        try:
            store.transition(job_id, JobState.RETRIEVING)
            store.save(store.load(job_id))
        except Exception:
            pass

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
        store.transition(job_id, JobState.SUCCEEDED)
        store.save(store.load(job_id))
        self._persist_result(settings, job_id, result)
        cleanup_ok = self._cleanup(settings, job_manager, staged)
        store.mark_cleanup(job_id, CleanupStatus.COMPLETE if cleanup_ok else CleanupStatus.FAILED)
        return result

    def _handle_failure(
        self,
        exc: Exception,
        *,
        job_id: str,
        settings: Settings,
        store: JobStore,
        job_manager: JobManager,
        staged: object,
        deployed: bool,
    ) -> TranscriptionResult:
        is_known = isinstance(exc, VoiceDetectHubError)
        sanitized = sanitize_message(str(exc))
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
            except (Exception, SystemExit):
                cancel_ok = False
        dataset_ok = True
        if not getattr(settings, "keep_remote_dataset", False):
            try:
                from kaggle import api as kaggle_api

                kaggle_api.dataset_delete(get_kaggle_username(), staged.dataset_slug, no_confirm=True)
            except (Exception, SystemExit):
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

    def _cleanup(self, settings: Settings, job_manager: JobManager, staged: object) -> bool:
        success = True
        try:
            job_manager.cancel()
        except (Exception, SystemExit):
            success = False
        if not getattr(settings, "keep_remote_dataset", False):
            try:
                from kaggle import api as kaggle_api

                kaggle_api.dataset_delete(get_kaggle_username(), staged.dataset_slug, no_confirm=True)
            except (Exception, SystemExit):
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
