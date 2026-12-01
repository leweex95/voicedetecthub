import json
from pathlib import Path

import pytest

from voicedetecthub.benchmarks import (
    BenchmarkCase,
    BenchmarkResult,
    BenchmarkRunner,
    character_error_rate,
    detect_silence_hallucination,
    end_to_end_rtf,
    peak_memory_bytes,
    real_time_factor,
    run_benchmark_suite,
    timestamp_violations,
    word_error_rate,
    write_benchmark_report,
)
from voicedetecthub.schemas import Segment, TranscriptionResult


def _result(text="hello world", duration=2.0, segments=None):
    if segments is None:
        segments = [Segment(id=0, start_seconds=0.0, end_seconds=1.2, text=text)]
    return TranscriptionResult(
        job_id="12345678",
        backend="local",
        model="tiny",
        task="transcribe",
        source_name="audio.wav",
        source_sha256="a" * 64,
        source_size_bytes=10,
        duration_seconds=duration,
        text=text,
        segments=segments,
        runtime={"python_version": "3.11", "platform": "x", "device": "cpu", "compute_type": "int8"},
        timing={"total_seconds": 2.0, "model_load_seconds": 0.5, "inference_seconds": 1.0},
    )


def test_word_error_rate_basic():
    assert word_error_rate("hello world", "hello world") == 0.0
    assert word_error_rate("hello world", "hello brave world") == pytest.approx(1 / 2)
    assert word_error_rate("", "") == 0.0
    assert word_error_rate("", "extra") == 1.0


def test_character_error_rate_basic():
    assert character_error_rate("abc", "abc") == 0.0
    assert character_error_rate("abc", "axc") == pytest.approx(1 / 3)


def test_real_time_factor():
    assert real_time_factor(2.0, 4.0) == 0.5
    assert end_to_end_rtf(4.0, 4.0) == 1.0
    with pytest.raises(ValueError):
        real_time_factor(1.0, 0.0)


def test_peak_memory_bytes_returns_int_or_none():
    value = peak_memory_bytes()
    assert value is None or isinstance(value, int)


def test_timestamp_violations_detects_issue():
    result = _result(duration=1.0, segments=[Segment(id=0, start_seconds=0.0, end_seconds=1.5, text="hi")])
    issues = timestamp_violations(result, tolerance=0.0)
    assert issues


def test_detect_silence_hallucination():
    result = _result(text="hallucinated")
    assert detect_silence_hallucination("", result) is True
    assert detect_silence_hallucination("reference", result) is False


def test_benchmark_runner_with_fake_transcriber(tmp_path):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"RIFF")

    def fake_transcribe(request):
        return _result(text="hello world")

    case = {"name": "en", "audio": str(audio), "reference": "hello world", "language": "en"}
    results = run_benchmark_suite([case], transcribe_func=fake_transcribe)
    assert len(results) == 1
    result = results[0]
    assert result.status == "completed"
    assert result.wer == 0.0
    assert result.cer == 0.0
    assert result.rtf_inference == pytest.approx(0.5)
    assert result.peak_memory_bytes is None or isinstance(result.peak_memory_bytes, int)


def test_write_benchmark_report_json_and_csv(tmp_path):
    result = BenchmarkResult(name="case", status="completed", wer=0.1, cer=0.2)
    json_path = tmp_path / "report.json"
    csv_path = tmp_path / "report.csv"
    write_benchmark_report(json_path, [result])
    write_benchmark_report(csv_path, [result], format="csv")
    assert json.loads(json_path.read_text()) [0]["name"] == "case"
    assert "name,status" in csv_path.read_text().splitlines()[0] or "name" in csv_path.read_text()


def test_benchmark_case_validation():
    audio = tmp_path if False else Path("/tmp/audio.wav")
    case = BenchmarkCase(name="x", audio_path=audio, reference_text="ref")
    assert case.has_reference is True
