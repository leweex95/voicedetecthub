"""Configuration precedence: explicit arguments, then ``VDH_*`` environment variables, then defaults.

No credentials are read here. Kaggle credentials stay in Kaggle's own config.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping

from .errors import ConfigurationError
from .schemas import Backend, Device, WhisperModel

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}
_MAX_SAFE_INPUT_BYTES = 20 * 1024 * 1024 * 1024


def _env(env: Mapping[str, str], name: str, default: str) -> str:
    value = env.get(name)
    return default if value is None or value.strip() == "" else value.strip()


def _env_int(env: Mapping[str, str], name: str, default: int, *, minimum: int = 0) -> int:
    raw = _env(env, name, str(default))
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be an integer, got {raw!r}") from exc
    if value < minimum:
        raise ConfigurationError(f"{name} must be >= {minimum}, got {value}")
    return value


def _env_float(env: Mapping[str, str], name: str, default: float, *, minimum: float = 0.0) -> float:
    raw = _env(env, name, str(default))
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be a number, got {raw!r}") from exc
    if value < minimum:
        raise ConfigurationError(f"{name} must be >= {minimum}, got {value}")
    return value


def _env_bool(env: Mapping[str, str], name: str, default: bool) -> bool:
    raw = _env(env, name, "true" if default else "false").lower()
    if raw in _TRUE:
        return True
    if raw in _FALSE:
        return False
    raise ConfigurationError(f"{name} must be a boolean (true/false), got {raw!r}")


@dataclass(frozen=True)
class Settings:
    default_backend: Backend = Backend.LOCAL
    local_model: WhisperModel = WhisperModel.SMALL
    kaggle_model: WhisperModel = WhisperModel.LARGE_V3
    device: Device = Device.CPU
    beam_size: int = 5
    vad_filter: bool = True
    word_timestamps: bool = False
    max_input_bytes: int = 2 * 1024 * 1024 * 1024
    max_duration_seconds: float = 4 * 60 * 60
    jobs_dir: Path = Path.home() / ".voicedetecthub" / "jobs"
    poll_interval_seconds: float = 15.0
    queued_timeout_seconds: float = 300.0
    run_timeout_seconds: float = 6 * 60 * 60
    download_timeout_seconds: float = 600.0
    max_attempts: int = 3
    accelerator: str = "nvidia-t4-x2"
    kernel_prefix: str = "vdh"
    dataset_prefix: str = "vdh-input"
    keep_remote_dataset: bool = False
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        if self.max_input_bytes < 1 or self.max_input_bytes > _MAX_SAFE_INPUT_BYTES:
            raise ConfigurationError(
                f"max_input_bytes must be between 1 and {_MAX_SAFE_INPUT_BYTES}, got {self.max_input_bytes}"
            )
        if self.max_duration_seconds <= 0:
            raise ConfigurationError("max_duration_seconds must be positive")
        if not 1 <= self.max_attempts <= 10:
            raise ConfigurationError("max_attempts must be between 1 and 10")
        if self.poll_interval_seconds <= 0:
            raise ConfigurationError("poll_interval_seconds must be positive")
        if self.queued_timeout_seconds <= 0 or self.run_timeout_seconds <= 0:
            raise ConfigurationError("queue and run timeouts must be positive")
        if not self.kernel_prefix or "/" in self.kernel_prefix:
            raise ConfigurationError("kernel_prefix must be a non-empty slug without '/'")
        if not self.dataset_prefix or "/" in self.dataset_prefix:
            raise ConfigurationError("dataset_prefix must be a non-empty slug without '/'")

    def resolve_model(self, backend: Backend, override: WhisperModel | None = None) -> WhisperModel:
        if override is not None:
            return override
        return self.kaggle_model if backend is Backend.KAGGLE else self.local_model

    def with_overrides(self, **overrides: object) -> "Settings":
        return replace(self, **overrides)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        env = os.environ if env is None else env
        try:
            backend = Backend(_env(env, "VDH_BACKEND", Backend.LOCAL.value).lower())
            device = Device(_env(env, "VDH_DEVICE", Device.CPU.value).lower())
            local_model = WhisperModel(_env(env, "VDH_LOCAL_MODEL", WhisperModel.SMALL.value).lower())
            kaggle_model = WhisperModel(_env(env, "VDH_KAGGLE_MODEL", WhisperModel.LARGE_V3.value).lower())
        except ValueError as exc:
            raise ConfigurationError(f"Invalid VDH_* configuration value: {exc}") from exc

        return cls(
            default_backend=backend,
            local_model=local_model,
            kaggle_model=kaggle_model,
            device=device,
            beam_size=_env_int(env, "VDH_BEAM_SIZE", 5, minimum=1),
            vad_filter=_env_bool(env, "VDH_VAD_FILTER", True),
            word_timestamps=_env_bool(env, "VDH_WORD_TIMESTAMPS", False),
            max_input_bytes=_env_int(env, "VDH_MAX_INPUT_BYTES", 2 * 1024 * 1024 * 1024, minimum=1),
            max_duration_seconds=_env_float(env, "VDH_MAX_DURATION_SECONDS", 4 * 60 * 60, minimum=0.001),
            jobs_dir=Path(_env(env, "VDH_JOBS_DIR", str(Path.home() / ".voicedetecthub" / "jobs"))).expanduser(),
            poll_interval_seconds=_env_float(env, "VDH_POLL_INTERVAL_SECONDS", 15.0, minimum=0.001),
            queued_timeout_seconds=_env_float(env, "VDH_QUEUED_TIMEOUT_SECONDS", 300.0, minimum=0.001),
            run_timeout_seconds=_env_float(env, "VDH_RUN_TIMEOUT_SECONDS", 6 * 60 * 60, minimum=0.001),
            download_timeout_seconds=_env_float(env, "VDH_DOWNLOAD_TIMEOUT_SECONDS", 600.0, minimum=0.001),
            max_attempts=_env_int(env, "VDH_MAX_ATTEMPTS", 3, minimum=1),
            accelerator=_env(env, "VDH_ACCELERATOR", "nvidia-t4-x2"),
            kernel_prefix=_env(env, "VDH_KERNEL_PREFIX", "vdh"),
            dataset_prefix=_env(env, "VDH_DATASET_PREFIX", "vdh-input"),
            keep_remote_dataset=_env_bool(env, "VDH_KEEP_REMOTE_DATASET", False),
            log_level=_env(env, "VDH_LOG_LEVEL", "INFO").upper(),
        )
