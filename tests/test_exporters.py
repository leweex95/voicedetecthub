import json
from pathlib import Path

import pytest

from voicedetecthub.exporters import (
    canonical_json,
    export,
    to_srt,
    to_txt,
    to_vtt,
    write_atomic,
)
from voicedetecthub.schemas import OutputFormat, Segment, TranscriptionResult


def _result(segments=None, text="hello world"):
    if segments is None:
        segments = [Segment(id=0, start_seconds=0.0, end_seconds=1.2, text="hello world")]
    return TranscriptionResult(
        job_id="12345678",
        backend="local",
        model="tiny",
        task="transcribe",
        source_name="audio.wav",
        source_sha256="a" * 64,
        source_size_bytes=10,
        duration_seconds=2.0,
        text=text,
        segments=segments,
        runtime={"python_version": "3.11", "platform": "x", "device": "cpu", "compute_type": "int8"},
        timing={"total_seconds": 1, "model_load_seconds": 0, "inference_seconds": 1},
    )


def test_canonical_json_is_stable_and_unicode():
    result = _result(text="Szia világ")
    first = canonical_json(result)
    second = canonical_json(result)
    assert first == second
    assert "Szia világ" in first
    assert first.endswith("\n")
    parsed = json.loads(first)
    assert parsed["schema_version"] == 1
    assert list(parsed.keys()) == sorted(parsed.keys())


def test_txt_export():
    result = _result(text="hello world")
    assert to_txt(result) == "hello world\n"


def test_srt_timestamps():
    result = _result()
    srt = to_srt(result)
    assert "00:00:00,000 --> 00:00:01,200" in srt
    assert "hello world" in srt


def test_vtt_header_and_timestamps():
    result = _result()
    vtt = to_vtt(result)
    assert vtt.startswith("WEBVTT")
    assert "00:00:00.000 --> 00:00:01.200" in vtt


def test_empty_segments_produce_no_cues():
    result = _result(segments=[], text="")
    assert to_srt(result) == ""
    assert to_vtt(result).strip() == "WEBVTT"


def test_write_atomic_creates_file(tmp_path):
    destination = tmp_path / "nested" / "out.json"
    returned = write_atomic(destination, '{"ok": true}\n')
    assert returned == destination
    assert destination.read_text(encoding="utf-8") == '{"ok": true}\n'


def test_export_writes_requested_format(tmp_path):
    result = _result()
    destination = tmp_path / "transcript.srt"
    content = export(result, OutputFormat.SRT, destination)
    assert destination.read_text(encoding="utf-8") == content
    assert "hello world" in content


def test_export_stdout_returns_content():
    result = _result()
    content = export(result, "json", None)
    assert '"text": "hello world"' in content
