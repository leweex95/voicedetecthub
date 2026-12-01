import hashlib
import json
import sys
import types
from pathlib import Path

import pytest

from voicedetecthub.audio import sha256_file
from voicedetecthub.backends.kaggle import KaggleBackend
from voicedetecthub.config import Settings
from voicedetecthub.errors import (
    ArtifactHashMismatchError,
    PollingError,
    RemoteBackendError,
    StaleArtifactError,
    SubmissionError,
)
from voicedetecthub.schemas import Backend, TranscriptionRequest, WhisperModel
from voicedetecthub.staging import StagedInput
try:
    from kaggle_connector.errors import KernelQueuedTimeout
except (ImportError, SystemExit):  # pragma: no cover - optional dependency
    KernelQueuedTimeout = None  # type: ignore[assignment]


RUN_NONCE = "0" * 32
JOB_ID = "job12345678"


class _AcceleratorValue:
    value = "nvidia-t4-x2"


class FakeAccelerator:
    NVIDIA_T4_X2 = _AcceleratorValue()


class FakeUUID:
    hex = RUN_NONCE


class FakeJobManager:
    def __init__(self, kernel_id: str) -> None:
        self.kernel_id = kernel_id
        self.cancelled = False
        self.deploy_result = True
        self.wait_status = "complete"
        self.wait_exception = None
        self.cancel_exception = None
        self.result_payload = None
        self.completion_payload = None
        self.result_hash = None

    def create_metadata(self, **kwargs: object) -> None:
        return None

    def python_to_notebook(self, source: str, destination: str) -> None:
        return None

    def deploy(self, *args: object, **kwargs: object) -> bool:
        return self.deploy_result

    def wait_until_complete(self, **kwargs: object) -> str:
        if self.wait_exception is not None:
            raise self.wait_exception
        if self.wait_status == "raise":
            raise RuntimeError("kernel failed")
        return self.wait_status

    def download_output(self, name: str, destination: str) -> Path:
        dest = Path(destination)
        dest.mkdir(parents=True, exist_ok=True)
        if name == "voicedetecthub_result.json":
            payload = self.result_payload
            assert payload is not None
            path = dest / name
            path.write_text(json.dumps(payload), encoding="utf-8")
            self.result_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            return path
        if name == "voicedetecthub_completion.json":
            completion = self.completion_payload
            assert completion is not None
            if self.result_hash is not None:
                completion = dict(completion)
                completion["result_sha256"] = self.result_hash
            path = dest / name
            path.write_text(json.dumps(completion), encoding="utf-8")
            return path
        raise FileNotFoundError(name)

    def get_logs(self) -> str:
        return "fake kernel log"

    def cancel(self) -> None:
        if self.cancel_exception is not None:
            raise self.cancel_exception
        self.cancelled = True


def _install_fakes(monkeypatch, tmp_path, staged_hash):
    fake_job_manager = FakeJobManager("testuser/vdh-job1234")

    def fake_stage(media_path, settings, *, job_id, work_dir):
        Path(work_dir).mkdir(parents=True, exist_ok=True)
        return StagedInput(
            dataset_id="testuser/vdh-input",
            dataset_slug="vdh-input",
            input_filename="input.wav",
            input_sha256=staged_hash,
            input_size_bytes=10,
            work_dir=Path(work_dir),
        )

    fake_kaggle = types.ModuleType("kaggle")
    fake_api = types.SimpleNamespace(dataset_delete=lambda *args, **kwargs: None)
    fake_kaggle.api = fake_api
    sys.modules["kaggle"] = fake_kaggle

    fake_kc = types.ModuleType("kaggle_connector")
    fake_kc.JobManager = lambda kernel_id: fake_job_manager
    fake_kc.get_kaggle_username = lambda: "testuser"
    fake_jobs = types.ModuleType("kaggle_connector.jobs")
    fake_jobs.Accelerator = FakeAccelerator
    fake_kc.jobs = fake_jobs
    sys.modules["kaggle_connector"] = fake_kc
    sys.modules["kaggle_connector.jobs"] = fake_jobs

    monkeypatch.setattr("voicedetecthub.backends.kaggle.JobManager", lambda kernel_id: fake_job_manager, raising=False)
    monkeypatch.setattr("voicedetecthub.backends.kaggle.get_kaggle_username", lambda: "testuser", raising=False)
    monkeypatch.setattr("voicedetecthub.backends.kaggle.Accelerator", FakeAccelerator, raising=False)
    monkeypatch.setattr("voicedetecthub.backends.kaggle.stage_private_input", fake_stage, raising=False)
    monkeypatch.setattr("voicedetecthub.backends.kaggle.uuid.uuid4", lambda: FakeUUID(), raising=False)
    return fake_job_manager


def _result_payload(job_id, run_nonce, input_hash, text="hello world"):
    return {
        "schema_version": 1,
        "job_id": job_id,
        "run_nonce": run_nonce,
        "backend": "kaggle",
        "model": "tiny",
        "task": "transcribe",
        "input_filename": "input.wav",
        "input_sha256": input_hash,
        "duration_seconds": 1.0,
        "detected_language": "en",
        "language_probability": 0.9,
        "segments": [
            {
                "id": 0,
                "start_seconds": 0.0,
                "end_seconds": 1.0,
                "text": text,
                "words": [],
            }
        ],
        "text": text,
        "warnings": [],
        "runtime": {
            "python_version": "3.13.0",
            "platform": "linux",
            "device": "cuda",
            "compute_type": "float16",
            "faster_whisper_version": "1.2.1",
            "gpu_name": "Tesla T4",
            "cuda_version": "13.0",
        },
        "timing": {
            "total_seconds": 1.0,
            "model_load_seconds": 0.5,
            "inference_seconds": 0.5,
        },
    }


def _completion_payload(job_id, run_nonce):
    return {
        "job_id": job_id,
        "run_nonce": run_nonce,
        "result_sha256": None,
        "completed_at": "2026-11-30T00:00:00Z",
    }


def test_kaggle_backend_full_lifecycle(silence_wav, tmp_path, monkeypatch):
    settings = Settings.from_env({}).with_overrides(jobs_dir=tmp_path / "jobs")
    source_hash = sha256_file(silence_wav)
    fake = _install_fakes(monkeypatch, tmp_path, source_hash)
    fake.result_payload = _result_payload(JOB_ID, RUN_NONCE, source_hash)
    fake.completion_payload = _completion_payload(JOB_ID, RUN_NONCE)

    from voicedetecthub.audio import probe_media

    media = probe_media(
        silence_wav,
        max_bytes=settings.max_input_bytes,
        max_duration_seconds=settings.max_duration_seconds,
    )
    request = TranscriptionRequest(
        input=silence_wav,
        backend=Backend.KAGGLE,
        model=WhisperModel.TINY,
        language="en",
    )
    result = KaggleBackend().transcribe(
        silence_wav,
        request,
        job_id=JOB_ID,
        media=media,
        source_sha256=source_hash,
        settings=settings,
    )

    assert result.backend is Backend.KAGGLE
    assert result.text == "hello world"
    assert result.runtime.gpu_name == "Tesla T4"
    assert result.timing.inference_seconds == pytest.approx(0.5)
    assert fake.cancelled is True

    from voicedetecthub.jobs import JobStore

    manifest = JobStore(settings.jobs_dir).load(JOB_ID)
    assert manifest.state.value == "succeeded"
    assert manifest.cleanup_status.value == "complete"
    assert manifest.kernel_id == "testuser/vdh-job12345678"
    assert manifest.run_nonce == RUN_NONCE
    manifest_text = (settings.jobs_dir / JOB_ID / "manifest.json").read_text(encoding="utf-8")
    assert "hello world" not in manifest_text


def test_kaggle_backend_submission_failure(silence_wav, tmp_path, monkeypatch):
    settings = Settings.from_env({}).with_overrides(jobs_dir=tmp_path / "jobs")
    source_hash = sha256_file(silence_wav)
    fake = _install_fakes(monkeypatch, tmp_path, source_hash)
    fake.deploy_result = False

    from voicedetecthub.audio import probe_media

    media = probe_media(
        silence_wav, max_bytes=settings.max_input_bytes, max_duration_seconds=settings.max_duration_seconds
    )
    request = TranscriptionRequest(input=silence_wav, backend=Backend.KAGGLE, model=WhisperModel.TINY)
    with pytest.raises(SubmissionError):
        KaggleBackend().transcribe(
            silence_wav,
            request,
            job_id=JOB_ID,
            media=media,
            source_sha256=source_hash,
            settings=settings,
        )
    from voicedetecthub.jobs import JobStore

    manifest = JobStore(settings.jobs_dir).load(JOB_ID)
    assert manifest.state.value == "failed"
    assert fake.cancelled is False


def test_kaggle_backend_polling_failure(silence_wav, tmp_path, monkeypatch):
    settings = Settings.from_env({}).with_overrides(jobs_dir=tmp_path / "jobs")
    source_hash = sha256_file(silence_wav)
    fake = _install_fakes(monkeypatch, tmp_path, source_hash)
    fake.wait_status = "error"

    from voicedetecthub.audio import probe_media

    media = probe_media(
        silence_wav, max_bytes=settings.max_input_bytes, max_duration_seconds=settings.max_duration_seconds
    )
    request = TranscriptionRequest(input=silence_wav, backend=Backend.KAGGLE, model=WhisperModel.TINY)
    with pytest.raises(PollingError):
        KaggleBackend().transcribe(
            silence_wav,
            request,
            job_id=JOB_ID,
            media=media,
            source_sha256=source_hash,
            settings=settings,
        )
    assert fake.cancelled is True
    from voicedetecthub.jobs import JobStore

    manifest = JobStore(settings.jobs_dir).load(JOB_ID)
    assert manifest.state.value == "failed"


def test_kaggle_backend_stale_completion(silence_wav, tmp_path, monkeypatch):
    settings = Settings.from_env({}).with_overrides(jobs_dir=tmp_path / "jobs")
    source_hash = sha256_file(silence_wav)
    fake = _install_fakes(monkeypatch, tmp_path, source_hash)
    fake.result_payload = _result_payload(JOB_ID, RUN_NONCE, source_hash)
    fake.completion_payload = _completion_payload(JOB_ID, "1" * 32)

    from voicedetecthub.audio import probe_media

    media = probe_media(
        silence_wav, max_bytes=settings.max_input_bytes, max_duration_seconds=settings.max_duration_seconds
    )
    request = TranscriptionRequest(input=silence_wav, backend=Backend.KAGGLE, model=WhisperModel.TINY)
    with pytest.raises(StaleArtifactError):
        KaggleBackend().transcribe(
            silence_wav,
            request,
            job_id=JOB_ID,
            media=media,
            source_sha256=source_hash,
            settings=settings,
        )


def test_kaggle_backend_input_hash_mismatch(silence_wav, tmp_path, monkeypatch):
    settings = Settings.from_env({}).with_overrides(jobs_dir=tmp_path / "jobs")
    source_hash = sha256_file(silence_wav)
    fake = _install_fakes(monkeypatch, tmp_path, source_hash)
    fake.result_payload = _result_payload(JOB_ID, RUN_NONCE, "f" * 64)
    fake.completion_payload = _completion_payload(JOB_ID, RUN_NONCE)

    from voicedetecthub.audio import probe_media

    media = probe_media(
        silence_wav, max_bytes=settings.max_input_bytes, max_duration_seconds=settings.max_duration_seconds
    )
    request = TranscriptionRequest(input=silence_wav, backend=Backend.KAGGLE, model=WhisperModel.TINY)
    with pytest.raises(ArtifactHashMismatchError):
        KaggleBackend().transcribe(
            silence_wav,
            request,
            job_id=JOB_ID,
            media=media,
            source_sha256=source_hash,
            settings=settings,
        )


def test_kaggle_backend_missing_optional_dependency(silence_wav, tmp_path, monkeypatch):
    monkeypatch.setattr("voicedetecthub.backends.kaggle.JobManager", None, raising=False)
    monkeypatch.setattr("voicedetecthub.backends.kaggle.get_kaggle_username", None, raising=False)
    monkeypatch.setattr("voicedetecthub.backends.kaggle.Accelerator", None, raising=False)
    settings = Settings.from_env({}).with_overrides(jobs_dir=tmp_path / "jobs")
    source_hash = sha256_file(silence_wav)
    request = TranscriptionRequest(input=silence_wav, backend=Backend.KAGGLE, model=WhisperModel.TINY)
    from voicedetecthub.audio import probe_media

    media = probe_media(
        silence_wav, max_bytes=settings.max_input_bytes, max_duration_seconds=settings.max_duration_seconds
    )
    with pytest.raises(RemoteBackendError):
        KaggleBackend().transcribe(
            silence_wav,
            request,
            job_id=JOB_ID,
            media=media,
            source_sha256=source_hash,
            settings=settings,
        )


@pytest.mark.skipif(KernelQueuedTimeout is None, reason="kaggle-gpu-connector is not installed")
def test_kaggle_backend_polling_timeout(silence_wav, tmp_path, monkeypatch):
    settings = Settings.from_env({}).with_overrides(jobs_dir=tmp_path / "jobs")
    source_hash = sha256_file(silence_wav)
    fake = _install_fakes(monkeypatch, tmp_path, source_hash)
    fake.wait_exception = KernelQueuedTimeout("queued too long")

    from voicedetecthub.audio import probe_media

    media = probe_media(
        silence_wav, max_bytes=settings.max_input_bytes, max_duration_seconds=settings.max_duration_seconds
    )
    request = TranscriptionRequest(input=silence_wav, backend=Backend.KAGGLE, model=WhisperModel.TINY)
    with pytest.raises(PollingError):
        KaggleBackend().transcribe(
            silence_wav,
            request,
            job_id=JOB_ID,
            media=media,
            source_sha256=source_hash,
            settings=settings,
        )

    from voicedetecthub.jobs import JobStore

    manifest = JobStore(settings.jobs_dir).load(JOB_ID)
    assert manifest.state.value == "failed"
    assert fake.cancelled is True


def test_kaggle_backend_cleanup_failure(silence_wav, tmp_path, monkeypatch):
    settings = Settings.from_env({}).with_overrides(jobs_dir=tmp_path / "jobs")
    source_hash = sha256_file(silence_wav)
    fake = _install_fakes(monkeypatch, tmp_path, source_hash)
    fake.result_payload = _result_payload(JOB_ID, RUN_NONCE, source_hash)
    fake.completion_payload = _completion_payload(JOB_ID, RUN_NONCE)
    fake.cancel_exception = RuntimeError("cancel failed")

    from voicedetecthub.audio import probe_media

    media = probe_media(
        silence_wav, max_bytes=settings.max_input_bytes, max_duration_seconds=settings.max_duration_seconds
    )
    request = TranscriptionRequest(input=silence_wav, backend=Backend.KAGGLE, model=WhisperModel.TINY)
    result = KaggleBackend().transcribe(
        silence_wav,
        request,
        job_id=JOB_ID,
        media=media,
        source_sha256=source_hash,
        settings=settings,
    )

    assert result.text == "hello world"
    from voicedetecthub.jobs import JobStore

    manifest = JobStore(settings.jobs_dir).load(JOB_ID)
    assert manifest.state.value == "succeeded"
    assert manifest.cleanup_status.value == "failed"


def test_kaggle_backend_stale_completion_job_id(silence_wav, tmp_path, monkeypatch):
    settings = Settings.from_env({}).with_overrides(jobs_dir=tmp_path / "jobs")
    source_hash = sha256_file(silence_wav)
    fake = _install_fakes(monkeypatch, tmp_path, source_hash)
    fake.result_payload = _result_payload(JOB_ID, RUN_NONCE, source_hash)
    completion = _completion_payload(JOB_ID, RUN_NONCE)
    completion["job_id"] = "other-job"
    fake.completion_payload = completion

    from voicedetecthub.audio import probe_media

    media = probe_media(
        silence_wav, max_bytes=settings.max_input_bytes, max_duration_seconds=settings.max_duration_seconds
    )
    request = TranscriptionRequest(input=silence_wav, backend=Backend.KAGGLE, model=WhisperModel.TINY)
    with pytest.raises(StaleArtifactError):
        KaggleBackend().transcribe(
            silence_wav,
            request,
            job_id=JOB_ID,
            media=media,
            source_sha256=source_hash,
            settings=settings,
        )


def test_kaggle_backend_stale_result_run_nonce(silence_wav, tmp_path, monkeypatch):
    settings = Settings.from_env({}).with_overrides(jobs_dir=tmp_path / "jobs")
    source_hash = sha256_file(silence_wav)
    fake = _install_fakes(monkeypatch, tmp_path, source_hash)
    result = _result_payload(JOB_ID, "1" * 32, source_hash)
    fake.result_payload = result
    fake.completion_payload = _completion_payload(JOB_ID, RUN_NONCE)

    from voicedetecthub.audio import probe_media

    media = probe_media(
        silence_wav, max_bytes=settings.max_input_bytes, max_duration_seconds=settings.max_duration_seconds
    )
    request = TranscriptionRequest(input=silence_wav, backend=Backend.KAGGLE, model=WhisperModel.TINY)
    with pytest.raises(StaleArtifactError):
        KaggleBackend().transcribe(
            silence_wav,
            request,
            job_id=JOB_ID,
            media=media,
            source_sha256=source_hash,
            settings=settings,
        )


def test_kaggle_backend_missing_output(silence_wav, tmp_path, monkeypatch):
    settings = Settings.from_env({}).with_overrides(jobs_dir=tmp_path / "jobs")
    source_hash = sha256_file(silence_wav)
    fake = _install_fakes(monkeypatch, tmp_path, source_hash)
    fake.download_output = lambda name, destination: (_ for _ in ()).throw(FileNotFoundError(name))

    from voicedetecthub.audio import probe_media

    media = probe_media(
        silence_wav, max_bytes=settings.max_input_bytes, max_duration_seconds=settings.max_duration_seconds
    )
    request = TranscriptionRequest(input=silence_wav, backend=Backend.KAGGLE, model=WhisperModel.TINY)
    with pytest.raises(RemoteBackendError):
        KaggleBackend().transcribe(
            silence_wav,
            request,
            job_id=JOB_ID,
            media=media,
            source_sha256=source_hash,
            settings=settings,
        )
