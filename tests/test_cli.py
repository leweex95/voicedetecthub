from pathlib import Path

from click.testing import CliRunner

from voicedetecthub.cli import cli
from voicedetecthub.schemas import TranscriptionResult, Segment


def _result():
    return TranscriptionResult(
        job_id="12345678",
        backend="local",
        model="tiny",
        task="transcribe",
        source_name="audio.wav",
        source_sha256="a" * 64,
        source_size_bytes=10,
        duration_seconds=1.0,
        text="hello",
        segments=[Segment(id=0, start_seconds=0.0, end_seconds=1.0, text="hello")],
        runtime={"python_version": "3.11", "platform": "x", "device": "cpu", "compute_type": "int8"},
        timing={"total_seconds": 1, "model_load_seconds": 0, "inference_seconds": 1},
    )


def test_cli_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "transcribe" in result.output


def test_cli_transcribe_mocked(monkeypatch, tmp_path):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"RIFF")
    monkeypatch.setattr("voicedetecthub.cli.run_transcription", lambda request, settings=None: _result())
    runner = CliRunner()
    result = runner.invoke(cli, ["transcribe", str(audio), "--format", "txt"])
    assert result.exit_code == 0
    assert "hello" in result.output


def test_cli_transcribe_writes_output(monkeypatch, tmp_path):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"RIFF")
    monkeypatch.setattr("voicedetecthub.cli.run_transcription", lambda request, settings=None: _result())
    destination = tmp_path / "out.json"
    runner = CliRunner()
    result = runner.invoke(cli, ["transcribe", str(audio), "--output", str(destination)])
    assert result.exit_code == 0
    assert destination.is_file()
    assert "Wrote" in result.output


def test_cli_transcribe_kaggle_mocked(monkeypatch, tmp_path):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"RIFF")
    monkeypatch.setattr("voicedetecthub.cli.run_transcription", lambda request, settings=None: _result())
    runner = CliRunner()
    result = runner.invoke(cli, ["transcribe", str(audio), "--backend", "kaggle", "--format", "txt"])
    assert result.exit_code == 0
    assert "hello" in result.output
