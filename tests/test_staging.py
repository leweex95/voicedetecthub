"""Tests for private Kaggle input staging."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace
from pathlib import Path

import pytest

from voicedetecthub.audio import sha256_file
from voicedetecthub.config import Settings
from voicedetecthub.errors import StagingError
from voicedetecthub.staging import stage_private_input


class FakeKaggleApi:
    def __init__(self, statuses=None):
        self.statuses = list(statuses or ["ready"])
        self.status_calls = []
        self.deleted = []
        self.created = []

    def dataset_status(self, dataset_id):
        self.status_calls.append(dataset_id)
        if not self.statuses:
            return "processing"
        value = self.statuses.pop(0)
        if value is None:
            raise RuntimeError("Forbidden")
        return value

    def dataset_create_new(self, folder, public=False, quiet=True):
        self.created.append((folder, public, quiet))

    def dataset_delete(self, username, dataset_slug, no_confirm=True):
        self.deleted.append((username, dataset_slug, no_confirm))


class FakeManager:
    def __init__(self, exc=None):
        self.exc = exc
        self.calls = []

    def sync_dataset(self, dataset_id, files, version_notes=""):
        if self.exc is not None:
            raise self.exc
        self.calls.append((dataset_id, [Path(p) for p in files], version_notes))
        return True


def _install_staging(monkeypatch, api, manager):
    monkeypatch.setattr("voicedetecthub.staging.DatasetManager", lambda: manager, raising=False)
    monkeypatch.setattr("voicedetecthub.staging.get_kaggle_username", lambda: "testuser", raising=False)
    monkeypatch.setattr("voicedetecthub.staging.kaggle_api", api, raising=False)
    monkeypatch.setattr("voicedetecthub.staging.time.sleep", lambda *_args, **_kwargs: None, raising=False)


def test_stage_private_input_returns_immutable_private_metadata(silence_wav, tmp_path, monkeypatch):
    api = FakeKaggleApi(["ready"])
    manager = FakeManager()
    _install_staging(monkeypatch, api, manager)

    settings = Settings.from_env({}).with_overrides(jobs_dir=tmp_path / "jobs")
    job_id = "job1234567890abcdef"
    staged = stage_private_input(silence_wav, settings, job_id=job_id, work_dir=tmp_path / "stage")

    assert staged.dataset_id == "testuser/vdh-input-job1234567890abc"
    assert staged.input_filename == "input.wav"
    assert staged.input_sha256 == sha256_file(silence_wav)
    assert staged.input_size_bytes == silence_wav.stat().st_size
    assert (staged.work_dir / "input.wav").is_file()
    assert len(manager.calls) == 1
    assert manager.calls[0][0] == staged.dataset_id
    assert manager.calls[0][1] == [staged.work_dir / "input.wav"]
    assert "job1234567890abcdef" in manager.calls[0][2]
    assert api.status_calls == [staged.dataset_id]
    assert api.deleted == []


def test_stage_private_input_waits_for_readiness(silence_wav, tmp_path, monkeypatch):
    api = FakeKaggleApi(["processing", "ready"])
    manager = FakeManager()
    _install_staging(monkeypatch, api, manager)

    settings = Settings.from_env({}).with_overrides(jobs_dir=tmp_path / "jobs")
    staged = stage_private_input(silence_wav, settings, job_id="job12345678", work_dir=tmp_path / "stage")

    assert staged.dataset_id.endswith("job12345678")
    assert api.status_calls == [staged.dataset_id, staged.dataset_id]


def test_stage_private_input_uses_403_compatibility_shim(silence_wav, tmp_path, monkeypatch):
    exc = Exception("Forbidden")
    exc.response = SimpleNamespace(status_code=403)
    api = FakeKaggleApi(["ready"])
    manager = FakeManager(exc=exc)
    _install_staging(monkeypatch, api, manager)

    settings = Settings.from_env({}).with_overrides(jobs_dir=tmp_path / "jobs")
    staged = stage_private_input(silence_wav, settings, job_id="job12345678", work_dir=tmp_path / "stage")

    assert len(api.created) == 1
    assert api.created[0][1] is False
    assert api.created[0][2] is True
    assert (Path(api.created[0][0]) / "input.wav").is_file()


def test_stage_private_input_times_out_and_cleans_up(silence_wav, tmp_path, monkeypatch):
    exc = Exception("Forbidden")
    exc.response = SimpleNamespace(status_code=403)
    api = FakeKaggleApi([None, None])
    manager = FakeManager(exc=exc)
    _install_staging(monkeypatch, api, manager)

    settings = Settings.from_env({}).with_overrides(jobs_dir=tmp_path / "jobs", keep_remote_dataset=False)
    with pytest.raises(StagingError, match="did not become ready"):
        stage_private_input(silence_wav, settings, job_id="job12345678", work_dir=tmp_path / "stage")

    assert len(api.deleted) == 1
    assert api.deleted[0][1] == "vdh-input-job12345678"


def test_stage_private_input_retains_dataset_when_requested(silence_wav, tmp_path, monkeypatch):
    exc = Exception("Forbidden")
    exc.response = SimpleNamespace(status_code=403)
    api = FakeKaggleApi([None, None])
    manager = FakeManager(exc=exc)
    _install_staging(monkeypatch, api, manager)

    settings = Settings.from_env({}).with_overrides(jobs_dir=tmp_path / "jobs", keep_remote_dataset=True)
    with pytest.raises(StagingError, match="did not become ready"):
        stage_private_input(silence_wav, settings, job_id="job12345678", work_dir=tmp_path / "stage")

    assert api.deleted == []


def test_stage_private_input_requires_optional_dependencies(silence_wav, tmp_path, monkeypatch):
    monkeypatch.setattr("voicedetecthub.staging.DatasetManager", None, raising=False)
    monkeypatch.setattr("voicedetecthub.staging.get_kaggle_username", None, raising=False)
    monkeypatch.setattr("voicedetecthub.staging.kaggle_api", None, raising=False)

    settings = Settings.from_env({}).with_overrides(jobs_dir=tmp_path / "jobs")
    with pytest.raises(StagingError):
        stage_private_input(silence_wav, settings, job_id="job12345678", work_dir=tmp_path / "stage")
