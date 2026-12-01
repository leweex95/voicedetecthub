from pathlib import Path

import pytest

from voicedetecthub.backends.kaggle import KaggleBackend
from voicedetecthub.config import Settings
from voicedetecthub.jobs import JobStore, new_manifest
from voicedetecthub.schemas import Backend, JobState, WhisperModel


def test_cancel_does_not_affect_other_job(tmp_path):
    settings = Settings.from_env({}).with_overrides(jobs_dir=tmp_path / "jobs")
    store = JobStore(settings.jobs_dir)

    for job_id in ("jobaaaaaaaa", "jobbbbbbbbb"):
        manifest = new_manifest(
            job_id=job_id,
            request_fingerprint="b" * 64,
            input_sha256="a" * 64,
            input_size_bytes=10,
            backend=Backend.KAGGLE,
            model=WhisperModel.TINY,
        )
        store.save(manifest)
        store.transition(job_id, JobState.STAGING, kernel_id=f"user/{job_id}", run_nonce="n" * 8, staged_dataset="user/ds", staged_input_filename="input.wav", staged_input_sha256="a" * 64)
        store.transition(job_id, JobState.QUEUED)
        store.transition(job_id, JobState.RUNNING)

    import voicedetecthub.backends.kaggle as kb

    class FakeManager:
        def __init__(self, kernel_id):
            self.kernel_id = kernel_id
            self.cancelled = False

        def cancel(self):
            self.cancelled = True

    original = kb.JobManager
    kb.JobManager = lambda kernel_id: FakeManager(kernel_id)
    try:
        assert KaggleBackend().cancel("jobaaaaaaaa", settings=settings) is True
    finally:
        kb.JobManager = original

    assert store.load("jobaaaaaaaa").state is JobState.CANCELLED
    assert store.load("jobbbbbbbbb").state is JobState.RUNNING
