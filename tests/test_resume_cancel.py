import wave
from pathlib import Path

import pytest

from voicedetecthub.audio import probe_media, sha256_file
from voicedetecthub.backends.kaggle import KaggleBackend
from voicedetecthub.config import Settings
from voicedetecthub.jobs import JobStore
from voicedetecthub.schemas import Backend, JobState, TranscriptionRequest, WhisperModel
from test_kaggle_backend import _install_fakes, _result_payload, _completion_payload, RUN_NONCE, JOB_ID


@pytest.fixture
def tmp_wav(tmp_path):
    path = tmp_path / "audio.wav"
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\x00\x00" * 16000)
    return path


def test_resume_does_not_redeploy(tmp_wav, tmp_path, monkeypatch):
    settings = Settings.from_env({}).with_overrides(jobs_dir=tmp_path / "jobs")
    source_hash = sha256_file(tmp_wav)
    fake = _install_fakes(monkeypatch, tmp_wav, source_hash)
    fake.wait_status = "raise"
    fake.result_payload = _result_payload(JOB_ID, RUN_NONCE, source_hash)
    fake.completion_payload = _completion_payload(JOB_ID, RUN_NONCE)

    media = probe_media(tmp_wav, max_bytes=settings.max_input_bytes, max_duration_seconds=settings.max_duration_seconds)
    request = TranscriptionRequest(input=tmp_wav, backend=Backend.KAGGLE, model=WhisperModel.TINY)

    try:
        KaggleBackend().transcribe(tmp_wav, request, job_id=JOB_ID, media=media, source_sha256=source_hash, settings=settings)
    except Exception:
        pass

    # Simulate an interrupted process: the manifest remains non-terminal.
    from voicedetecthub.jobs import JobStore
    store = JobStore(settings.jobs_dir)
    manifest = store.load(JOB_ID)
    manifest = manifest.model_copy(update={"state": JobState.RUNNING})
    store.save(manifest)

    fake.wait_status = "complete"
    fake.wait_exception = None
    fake.result_payload = _result_payload(JOB_ID, RUN_NONCE, source_hash)
    fake.completion_payload = _completion_payload(JOB_ID, RUN_NONCE)

    deploy_calls = []
    original_deploy = fake.deploy

    def counting_deploy(*args, **kwargs):
        deploy_calls.append(1)
        return original_deploy(*args, **kwargs)

    fake.deploy = counting_deploy

    result = KaggleBackend().transcribe(tmp_wav, request, job_id=JOB_ID, media=media, source_sha256=source_hash, settings=settings)
    assert result.text == "hello world"
    assert deploy_calls == []


def test_cancel_owned_job(tmp_wav, tmp_path, monkeypatch):
    settings = Settings.from_env({}).with_overrides(jobs_dir=tmp_path / "jobs")
    source_hash = sha256_file(tmp_wav)
    fake = _install_fakes(monkeypatch, tmp_wav, source_hash)

    manifest = JobStore(settings.jobs_dir).save if False else None
    from voicedetecthub.jobs import new_manifest

    job_manifest = new_manifest(
        job_id=JOB_ID,
        request_fingerprint="b" * 64,
        input_sha256=source_hash,
        input_size_bytes=10,
        backend=Backend.KAGGLE,
        model=WhisperModel.TINY,
    )
    store = JobStore(settings.jobs_dir)
    store.save(job_manifest)
    store.transition(JOB_ID, JobState.STAGING, kernel_id="testuser/vdh-job12345678", run_nonce=RUN_NONCE, staged_dataset="testuser/vdh-input", staged_input_filename="input.wav", staged_input_sha256=source_hash)
    store.transition(JOB_ID, JobState.QUEUED)
    store.transition(JOB_ID, JobState.RUNNING)

    cancelled = KaggleBackend().cancel(JOB_ID, settings=settings)
    assert cancelled is True
    assert fake.cancelled is True
    assert store.load(JOB_ID).state is JobState.CANCELLED
