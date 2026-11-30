import json
from pathlib import Path

import pytest

from voicedetecthub.jobs import JobStore, sanitize_message, new_manifest
from voicedetecthub.schemas import Backend, CleanupStatus, JobState, WhisperModel


def test_job_store_round_trip(tmp_path):
    store = JobStore(tmp_path / "jobs")
    manifest = new_manifest(
        job_id="12345678",
        request_fingerprint="b" * 64,
        input_sha256="a" * 64,
        input_size_bytes=10,
        backend=Backend.LOCAL,
        model=WhisperModel.TINY,
    )
    path = store.save(manifest)
    assert path.is_file()
    loaded = store.load("12345678")
    assert loaded.job_id == "12345678"
    assert loaded.state is JobState.VALIDATED
    assert loaded.cleanup_status is CleanupStatus.NOT_REQUESTED


def test_job_store_transition_persists(tmp_path):
    store = JobStore(tmp_path / "jobs")
    manifest = new_manifest(
        job_id="12345678",
        request_fingerprint="b" * 64,
        input_sha256="a" * 64,
        input_size_bytes=10,
        backend=Backend.LOCAL,
        model=WhisperModel.TINY,
    )
    store.save(manifest)
    updated = store.transition("12345678", JobState.STAGING)
    assert updated.state is JobState.STAGING
    assert store.load("12345678").state is JobState.STAGING


def test_job_store_invalid_job_id_rejected(tmp_path):
    store = JobStore(tmp_path / "jobs")
    with pytest.raises(Exception):
        store.job_dir("bad")


def test_sanitize_message_redacts_secrets_and_paths():
    message = "failed at C:\\Users\\alice\\secret.txt with KAGGLE_KEY=abc123 and token=xyz"
    sanitized = sanitize_message(message)
    assert "abc123" not in sanitized
    assert "xyz" not in sanitized
    assert "<home>" in sanitized
    assert "KAGGLE_KEY=<redacted>" in sanitized


def test_list_jobs_skips_invalid_directories(tmp_path):
    store = JobStore(tmp_path / "jobs")
    manifest = new_manifest(
        job_id="12345678",
        request_fingerprint="b" * 64,
        input_sha256="a" * 64,
        input_size_bytes=10,
        backend=Backend.LOCAL,
        model=WhisperModel.TINY,
    )
    store.save(manifest)
    (tmp_path / "jobs" / "not-a-job").mkdir(parents=True, exist_ok=True)
    (tmp_path / "jobs" / "not-a-job" / "manifest.json").write_text("{bad", encoding="utf-8")
    jobs = store.list_jobs()
    assert [job.job_id for job in jobs] == ["12345678"]
    assert json.loads((tmp_path / "jobs" / "12345678" / "manifest.json").read_text())["job_id"] == "12345678"
