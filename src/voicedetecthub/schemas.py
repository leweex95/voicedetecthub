"""Versioned request, result and job contracts.

The canonical result is schema version 1. Unknown extra fields are rejected so
that a newer producer cannot silently pass an incompatible payload.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = 1
TIMESTAMP_TOLERANCE_SECONDS = 1.0
MAX_ERROR_LENGTH = 2000
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_LANGUAGE = re.compile(r"^[a-z]{2,3}$")
_SAFE_ARTIFACT_NAME = re.compile(r"^[^/\\\x00-\x1f]+$")


class Backend(str, Enum):
    LOCAL = "local"
    KAGGLE = "kaggle"


class Device(str, Enum):
    CPU = "cpu"
    CUDA = "cuda"


class Task(str, Enum):
    TRANSCRIBE = "transcribe"


class OutputFormat(str, Enum):
    JSON = "json"
    TXT = "txt"
    SRT = "srt"
    VTT = "vtt"


class WhisperModel(str, Enum):
    TINY = "tiny"
    TINY_EN = "tiny.en"
    BASE = "base"
    BASE_EN = "base.en"
    SMALL = "small"
    SMALL_EN = "small.en"
    MEDIUM = "medium"
    MEDIUM_EN = "medium.en"
    LARGE_V1 = "large-v1"
    LARGE_V2 = "large-v2"
    LARGE_V3 = "large-v3"
    LARGE_V3_TURBO = "large-v3-turbo"
    TURBO = "turbo"
    DISTIL_LARGE_V3 = "distil-large-v3"


DEFAULT_LOCAL_MODEL = WhisperModel.SMALL
DEFAULT_KAGGLE_MODEL = WhisperModel.LARGE_V3


class JobState(str, Enum):
    VALIDATED = "validated"
    STAGING = "staging"
    QUEUED = "queued"
    RUNNING = "running"
    RETRIEVING = "retrieving"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    CANCEL_REQUESTED = "cancel_requested"


class CleanupStatus(str, Enum):
    NOT_REQUESTED = "not_requested"
    PENDING = "pending"
    COMPLETE = "complete"
    FAILED = "failed"
    RETAINED = "retained"
    NOT_APPLICABLE = "not_applicable"


_TERMINAL_STATES = {JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED}
_ALLOWED_TRANSITIONS: dict[JobState, set[JobState]] = {
    JobState.VALIDATED: {JobState.STAGING, JobState.FAILED, JobState.CANCELLED, JobState.CANCEL_REQUESTED},
    JobState.STAGING: {JobState.QUEUED, JobState.FAILED, JobState.CANCELLED, JobState.CANCEL_REQUESTED},
    JobState.QUEUED: {JobState.RUNNING, JobState.FAILED, JobState.CANCELLED, JobState.CANCEL_REQUESTED},
    JobState.RUNNING: {JobState.RETRIEVING, JobState.FAILED, JobState.CANCELLED, JobState.CANCEL_REQUESTED},
    JobState.RETRIEVING: {JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED, JobState.CANCEL_REQUESTED},
    JobState.CANCEL_REQUESTED: {JobState.CANCELLED, JobState.FAILED},
    JobState.SUCCEEDED: set(),
    JobState.FAILED: set(),
    JobState.CANCELLED: set(),
}


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _validate_hex64(value: str, field_name: str) -> str:
    normalized = value.strip().lower()
    if not _HEX64.fullmatch(normalized):
        raise ValueError(f"{field_name} must be a 64-character lowercase SHA-256 hex digest")
    return normalized


def _safe_basename(value: str) -> str:
    name = Path(value).name.strip()
    if not name or name in {".", ".."}:
        raise ValueError("file name must not be empty")
    if any(ord(char) < 32 for char in name):
        raise ValueError("file name must not contain control characters")
    return name


class TranscriptionRequest(BaseModel):
    """A validated local transcription request.

    ``model=None`` resolves to the documented default for the selected backend.
    The input path is checked for existence by the media/engine layer so that
    this contract stays usable for planning and tests.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    input: Path
    backend: Backend = Backend.LOCAL
    model: WhisperModel | None = None
    language: str | None = None
    task: Task = Task.TRANSCRIBE
    beam_size: int = Field(default=5, ge=1, le=10)
    vad_filter: bool = True
    word_timestamps: bool = False
    device: Device = Device.CPU

    @field_validator("input")
    @classmethod
    def _input_path(cls, value: Path) -> Path:
        if not str(value).strip():
            raise ValueError("input path must not be empty")
        return Path(value).expanduser()

    @field_validator("language")
    @classmethod
    def _language(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip().lower()
        if normalized in {"", "auto"}:
            return None
        if not _LANGUAGE.fullmatch(normalized):
            raise ValueError("language must be a 2-3 letter ISO code such as 'en', 'hu' or 'de'")
        return normalized

    @model_validator(mode="after")
    def _compatible_options(self) -> "TranscriptionRequest":
        model = self.resolved_model
        if model.value.endswith(".en") and self.language not in (None, "en"):
            raise ValueError(f"model '{model.value}' is English-only; choose a multilingual model or use language='en'")
        if self.backend is Backend.KAGGLE and self.word_timestamps:
            raise ValueError("word_timestamps is not supported by the Kaggle backend yet; use the local backend")
        return self

    @property
    def resolved_model(self) -> WhisperModel:
        if self.model is not None:
            return self.model
        return DEFAULT_KAGGLE_MODEL if self.backend is Backend.KAGGLE else DEFAULT_LOCAL_MODEL

    def request_fingerprint(self, input_sha256: str) -> str:
        """Stable fingerprint of semantics-affecting options and input content."""
        payload = {
            "schema_version": SCHEMA_VERSION,
            "backend": self.backend.value,
            "model": self.resolved_model.value,
            "language": self.language,
            "task": self.task.value,
            "beam_size": self.beam_size,
            "vad_filter": self.vad_filter,
            "word_timestamps": self.word_timestamps,
            "device": self.device.value,
            "input_sha256": _validate_hex64(input_sha256, "input_sha256"),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


class SegmentWord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    start_seconds: float = Field(ge=0, allow_inf_nan=False)
    end_seconds: float = Field(ge=0, allow_inf_nan=False)
    probability: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)

    @model_validator(mode="after")
    def _ordered(self) -> "SegmentWord":
        if self.end_seconds < self.start_seconds:
            raise ValueError("word end_seconds must be greater than or equal to start_seconds")
        return self


class Segment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int = Field(ge=0)
    start_seconds: float = Field(ge=0, allow_inf_nan=False)
    end_seconds: float = Field(ge=0, allow_inf_nan=False)
    text: str
    words: list[SegmentWord] = Field(default_factory=list)

    @model_validator(mode="after")
    def _ordered(self) -> "Segment":
        if self.end_seconds < self.start_seconds:
            raise ValueError("segment end_seconds must be greater than or equal to start_seconds")
        return self


class RuntimeInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    python_version: str
    platform: str
    device: str
    compute_type: str
    faster_whisper_version: str | None = None
    ctranslate2_version: str | None = None
    gpu_name: str | None = None
    cuda_version: str | None = None


class TimingMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_seconds: float = Field(ge=0, allow_inf_nan=False)
    model_load_seconds: float = Field(ge=0, allow_inf_nan=False)
    inference_seconds: float = Field(ge=0, allow_inf_nan=False)
    upload_seconds: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    queue_seconds: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    download_seconds: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class TranscriptionResult(BaseModel):
    """Canonical schema v1 result. Confidence is not calibrated accuracy."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = SCHEMA_VERSION
    job_id: str = Field(min_length=8, max_length=64)
    created_at: datetime = Field(default_factory=utc_now)
    backend: Backend
    model: WhisperModel
    task: Task
    source_name: str
    source_sha256: str
    source_size_bytes: int = Field(ge=0)
    duration_seconds: float = Field(ge=0, allow_inf_nan=False)
    detected_language: str | None = None
    language_probability: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    segments: list[Segment] = Field(default_factory=list)
    text: str = ""
    warnings: list[str] = Field(default_factory=list)
    runtime: RuntimeInfo
    timing: TimingMetadata

    @field_validator("created_at")
    @classmethod
    def _created_at(cls, value: datetime) -> datetime:
        return _ensure_utc(value)

    @field_validator("source_name")
    @classmethod
    def _source_name(cls, value: str) -> str:
        return _safe_basename(value)

    @field_validator("source_sha256")
    @classmethod
    def _source_hash(cls, value: str) -> str:
        return _validate_hex64(value, "source_sha256")

    @field_validator("detected_language")
    @classmethod
    def _detected_language(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip().lower()
        if not _LANGUAGE.fullmatch(normalized):
            raise ValueError("detected_language must be a 2-3 letter ISO code")
        return normalized

    @model_validator(mode="after")
    def _segment_invariants(self) -> "TranscriptionResult":
        ids: set[int] = set()
        previous_start = -math.inf
        for segment in self.segments:
            if segment.id in ids:
                raise ValueError(f"duplicate segment id {segment.id}")
            ids.add(segment.id)
            if segment.start_seconds < previous_start:
                raise ValueError("segment start times must be monotonic")
            previous_start = segment.start_seconds
            if segment.end_seconds > self.duration_seconds + TIMESTAMP_TOLERANCE_SECONDS:
                raise ValueError(
                    f"segment {segment.id} ends at {segment.end_seconds:.3f}s, beyond "
                    f"duration {self.duration_seconds:.3f}s plus tolerance"
                )
            for word in segment.words:
                if word.end_seconds > self.duration_seconds + TIMESTAMP_TOLERANCE_SECONDS:
                    raise ValueError(f"segment {segment.id} has a word beyond the media duration")
        if self.language_probability is not None and self.detected_language is None:
            raise ValueError("language_probability requires detected_language")
        return self


class ArtifactSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    sha256: str | None = None
    size_bytes: int | None = Field(default=None, ge=0)
    required: bool = True

    @field_validator("name")
    @classmethod
    def _artifact_name(cls, value: str) -> str:
        name = _safe_basename(value)
        if not _SAFE_ARTIFACT_NAME.fullmatch(name):
            raise ValueError("artifact name must be a plain file name")
        return name

    @field_validator("sha256")
    @classmethod
    def _artifact_hash(cls, value: str | None) -> str | None:
        return None if value is None else _validate_hex64(value, "artifact sha256")


class JobManifest(BaseModel):
    """Local job state and remote correlation. Never stores transcript text."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    schema_version: Literal[1] = SCHEMA_VERSION
    job_id: str = Field(min_length=8, max_length=64)
    request_fingerprint: str
    input_sha256: str
    input_size_bytes: int = Field(ge=0)
    backend: Backend
    model: WhisperModel
    state: JobState = JobState.VALIDATED
    attempt: int = Field(default=1, ge=1)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    submitted_at: datetime | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    staged_dataset: str | None = None
    staged_input_filename: str | None = None
    staged_input_sha256: str | None = None
    kernel_id: str | None = None
    run_nonce: str | None = None
    source_name: str | None = None
    source_size_bytes: int | None = Field(default=None, ge=0)
    source_duration_seconds: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    expected_artifacts: list[ArtifactSpec] = Field(default_factory=list)
    cleanup_status: CleanupStatus = CleanupStatus.NOT_REQUESTED
    error: str | None = Field(default=None, max_length=MAX_ERROR_LENGTH)

    @field_validator("request_fingerprint")
    @classmethod
    def _fingerprint(cls, value: str) -> str:
        return _validate_hex64(value, "request_fingerprint")

    @field_validator("input_sha256")
    @classmethod
    def _input_hash(cls, value: str) -> str:
        return _validate_hex64(value, "input_sha256")

    @field_validator("created_at", "updated_at", "submitted_at", "started_at", "completed_at")
    @classmethod
    def _manifest_time(cls, value: datetime | None) -> datetime | None:
        return None if value is None else _ensure_utc(value)

    @model_validator(mode="after")
    def _time_order(self) -> "JobManifest":
        if self.updated_at < self.created_at:
            raise ValueError("updated_at must not precede created_at")
        if self.completed_at is not None and self.completed_at < self.created_at:
            raise ValueError("completed_at must not precede created_at")
        return self

    def transition(self, state: JobState, *, error: str | None = None) -> "JobManifest":
        """Return a copy in a new state, rejecting invalid transitions."""
        if self.state in _TERMINAL_STATES:
            raise ValueError(f"job {self.job_id} is already terminal ({self.state.value})")
        if state not in _ALLOWED_TRANSITIONS[self.state]:
            raise ValueError(f"invalid job transition {self.state.value} -> {state.value}")
        now = utc_now()
        updates: dict[str, Any] = {"state": state, "updated_at": now}
        if state in _TERMINAL_STATES:
            updates["completed_at"] = now
        if error is not None:
            updates["error"] = error[:MAX_ERROR_LENGTH]
        return self.model_copy(update=updates)


class FileOutcomeStatus(str, Enum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"


class FileOutcome(BaseModel):
    """Outcome for one file in a batch."""

    input: str
    job_id: str
    status: FileOutcomeStatus
    result: TranscriptionResult | None = None
    error: str | None = None
    duration_seconds: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    @property
    def ok(self) -> bool:
        return self.status is FileOutcomeStatus.SUCCEEDED


class BatchManifest(BaseModel):
    """Persisted batch manifest with per-file outcomes."""

    batch_id: str
    backend: Backend
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    outcomes: list[FileOutcome] = Field(default_factory=list)


class BatchResult(BaseModel):
    """Returned result for a batch transcription run."""

    batch_id: str
    backend: Backend
    outcomes: list[FileOutcome] = Field(default_factory=list)

    @property
    def results(self) -> list[TranscriptionResult | None]:
        return [outcome.result for outcome in self.outcomes]

    @property
    def succeeded(self) -> int:
        return sum(1 for outcome in self.outcomes if outcome.status is FileOutcomeStatus.SUCCEEDED)

    @property
    def failed(self) -> int:
        return sum(1 for outcome in self.outcomes if outcome.status is FileOutcomeStatus.FAILED)

    @property
    def succeeded_outcomes(self) -> list[FileOutcome]:
        return [outcome for outcome in self.outcomes if outcome.status is FileOutcomeStatus.SUCCEEDED]

    @property
    def failed_outcomes(self) -> list[FileOutcome]:
        return [outcome for outcome in self.outcomes if outcome.status is FileOutcomeStatus.FAILED]


# Compatibility aliases used by callers and tests.
BatchOutcome = FileOutcome
BatchFileOutcome = FileOutcome
BatchFileResult = FileOutcome
BatchTranscriptionResult = BatchResult
