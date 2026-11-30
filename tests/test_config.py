from pathlib import Path

import pytest

from voicedetecthub.config import Settings
from voicedetecthub.errors import ConfigurationError


def test_settings_defaults():
    settings = Settings.from_env({})
    assert settings.default_backend.value == "local"
    assert settings.local_model.value == "small"
    assert settings.kaggle_model.value == "large-v3"
    assert settings.jobs_dir == Path.home() / ".voicedetecthub" / "jobs"


def test_settings_env_overrides():
    env = {
        "VDH_BACKEND": "kaggle",
        "VDH_LOCAL_MODEL": "tiny",
        "VDH_DEVICE": "cuda",
        "VDH_MAX_INPUT_BYTES": "1000",
        "VDH_JOBS_DIR": "/tmp/vdh-jobs",
        "VDH_KEEP_REMOTE_DATASET": "true",
    }
    settings = Settings.from_env(env)
    assert settings.default_backend.value == "kaggle"
    assert settings.local_model.value == "tiny"
    assert settings.device.value == "cuda"
    assert settings.max_input_bytes == 1000
    assert settings.jobs_dir == Path("/tmp/vdh-jobs")
    assert settings.keep_remote_dataset is True


def test_settings_invalid_boolean_raises():
    with pytest.raises(ConfigurationError):
        Settings.from_env({"VDH_VAD_FILTER": "maybe"})


def test_settings_invalid_model_raises():
    with pytest.raises(ConfigurationError):
        Settings.from_env({"VDH_LOCAL_MODEL": "not-a-model"})


def test_settings_max_input_bytes_upper_bound():
    with pytest.raises(ConfigurationError):
        Settings(max_input_bytes=100 * 1024 * 1024 * 1024)
