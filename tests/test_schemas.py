import json
import math
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from voicedetecthub.schemas import (
    Backend,
    JobManifest,
    JobState,
    Segment,
    TranscriptionRequest,
    TranscriptionResult,
    WhisperModel,
    utc_now,
)


def test_request_defaults_and_model_resolution():
    req = TranscriptionRequest(input="audio.wav")
    assert req.backend is Backend.LOCAL
    assert req.resolved_model is WhisperModel.SMALL
    assert req.language is None
    assert req.beam_size == 5
    assert req.vad_filter is True


def test_request_kaggle_default_model():
    req = TranscriptionRequest(input="audio.wav", backend="kaggle")
    assert req.resolved_model is WhisperModel.LARGE_V3


def test_request_language_auto_becomes_none():
    req = TranscriptionRequest(input="audio.wav", language="auto")
    assert req.language is None


def test_request_rejects_english_only_model_with_other_language():
    with pytest.raises(ValidationError):
        TranscriptionRequest(input="audio.wav", model="tiny.en", language="hu")


def test_request_rejects_kaggle_word_timestamps():
    with pytest.raises(ValidationError):
        TranscriptionRequest(input="audio.wav", backend="kaggle", word_timestamps=True)


def test_request_fingerprint_stable_and_sensitive_to_options():
    req = TranscriptionRequest(input="audio.wav", language="en")
    left = req.request_fingerprint("a" * 64)
    right = req.request_fingerprint("a" * 64)
    changed = TranscriptionRequest(input="audio.wav", language="de").request_fingerprint("a" * 64)
    assert left == right
    assert left != changed
    assert len(left) == 64


def test_result_segment_invariants():
    with pytest.raises(ValidationError):
        TranscriptionResult(
            job_id="12345678",
            backend="local",
            model="tiny",
            task="transcribe",
            source_name="audio.wav",
            source_sha256="a" * 64,
            source_size_bytes=10,
            duration_seconds=1.0,
            segments=[Segment(id=0, start_seconds=2.0, end_seconds=3.0, text="x")],
            runtime={"python_version": "3.11", "platform": "x", "device": "cpu", "compute_type": "int8"},
            timing={"total_seconds": 1, "model_load_seconds": 0, "inference_seconds": 1},
        )


def test_result_monotonic_starts():
    with pytest.raises(ValidationError):
        TranscriptionResult(
            job_id="12345678",
            backend="local",
            model="tiny",
            task="transcribe",
            source_name="audio.wav",
            source_sha256="a" * 64,
            source_size_bytes=10,
            duration_seconds=2.0,
            segments=[
                Segment(id=0, start_seconds=1.0, end_seconds=1.5, text="b"),
                Segment(id=1, start_seconds=0.5, end_seconds=1.0, text="a"),
            ],
            runtime={"python_version": "3.11", "platform": "x", "device": "cpu", "compute_type": "int8"},
            timing={"total_seconds": 1, "model_load_seconds": 0, "inference_seconds": 1},
        )


def test_result_duplicate_ids_rejected():
    with pytest.raises(ValidationError):
        TranscriptionResult(
            job_id="12345678",
            backend="local",
            model="tiny",
            task="transcribe",
            source_name="audio.wav",
            source_sha256="a" * 64,
            source_size_bytes=10,
            duration_seconds=2.0,
            segments=[
                Segment(id=0, start_seconds=0.0, end_seconds=1.0, text="a"),
                Segment(id=0, start_seconds=1.0, end_seconds=2.0, text="b"),
            ],
            runtime={"python_version": "3.11", "platform": "x", "device": "cpu", "compute_type": "int8"},
            timing={"total_seconds": 1, "model_load_seconds": 0, "inference_seconds": 1},
        )


def test_result_serializes_with_unicode():
    result = TranscriptionResult(
        job_id="12345678",
        backend="local",
        model="tiny",
        task="transcribe",
        source_name="audio.wav",
        source_sha256="a" * 64,
        source_size_bytes=10,
        duration_seconds=1.0,
        text="Szia világ",
        runtime={"python_version": "3.11", "platform": "x", "device": "cpu", "compute_type": "int8"},
        timing={"total_seconds": 1, "model_load_seconds": 0, "inference_seconds": 1},
    )
    payload = json.loads(result.model_dump_json())
    assert payload["text"] == "Szia világ"
    assert payload["schema_version"] == 1


def test_job_manifest_transition_rules():
    manifest = JobManifest(
        job_id="12345678",
        request_fingerprint="b" * 64,
        input_sha256="a" * 64,
        input_size_bytes=10,
        backend="local",
        model="tiny",
    )
    updated = manifest.transition(JobState.STAGING)
    assert updated.state is JobState.STAGING
    assert updated.updated_at >= manifest.created_at
    with pytest.raises(ValueError):
        updated.transition(JobState.SUCCEEDED)
    terminal = updated.transition(JobState.FAILED)
    with pytest.raises(ValueError):
        terminal.transition(JobState.QUEUED)


def test_job_manifest_rejects_unknown_major_version():
    with pytest.raises(ValidationError):
        JobManifest.model_validate_json(
            json.dumps(
                {
                    "schema_version": 2,
                    "job_id": "12345678",
                    "request_fingerprint": "b" * 64,
                    "input_sha256": "a" * 64,
                    "input_size_bytes": 10,
                    "backend": "local",
                    "model": "tiny",
                }
            )
        )
