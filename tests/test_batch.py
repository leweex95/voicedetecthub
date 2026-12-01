import wave
from pathlib import Path

import pytest

from voicedetecthub.config import Settings
from voicedetecthub.engine import transcribe_batch
from voicedetecthub.schemas import Backend, TranscriptionResult, WhisperModel


@pytest.fixture
def tmp_wav(tmp_path):
    path = tmp_path / "audio.wav"
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\x00\x00" * 16000)
    return path


def test_batch_local_mixed_outcomes(monkeypatch, tmp_wav, tmp_path):
    settings = Settings.from_env({}).with_overrides(jobs_dir=tmp_path / "jobs")
    import voicedetecthub.providers.whisper as w

    class FakeProvider:
        def __init__(self, model, device):
            self.model = model
            self.device = device
            self.load_count = 0

        def transcribe(self, audio_path, request, context):
            if "bad" in str(audio_path):
                raise RuntimeError("boom")
            return TranscriptionResult(
                job_id=context.job_id,
                backend=Backend.LOCAL,
                model=self.model,
                task=request.task,
                source_name=context.media.path.name,
                source_sha256=context.source_sha256,
                source_size_bytes=context.media.size_bytes,
                duration_seconds=context.media.duration_seconds,
                text="hello",
                segments=[],
                runtime={"python_version": "3.11", "platform": "x", "device": "cpu", "compute_type": "int8"},
                timing={"total_seconds": 1, "model_load_seconds": 0, "inference_seconds": 1},
            )

        def unload(self):
            pass

    monkeypatch.setattr(w, "FasterWhisperProvider", FakeProvider)

    good = tmp_wav
    bad = tmp_path / "bad.wav"
    bad.write_bytes(tmp_wav.read_bytes())

    result = transcribe_batch([good, bad], settings=settings, backend=Backend.LOCAL, model=WhisperModel.TINY)
    assert result.succeeded == 1
    assert result.failed == 1
    assert result.outcomes[0].status.value == "succeeded"
    assert result.outcomes[1].status.value == "failed"
    assert (settings.jobs_dir / "batches" / f"{result.batch_id}.json").is_file()


def test_batch_remote_mocked(monkeypatch, tmp_path):
    settings = Settings.from_env({}).with_overrides(jobs_dir=tmp_path / "jobs")
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"RIFF")

    def fake_transcribe(request, settings=None):
        return TranscriptionResult(
            job_id="job12345",
            backend=Backend.KAGGLE,
            model=WhisperModel.TINY,
            task=request.task,
            source_name="a.wav",
            source_sha256="a" * 64,
            source_size_bytes=10,
            duration_seconds=1.0,
            text="hi",
            segments=[],
            runtime={"python_version": "3.11", "platform": "x", "device": "cuda", "compute_type": "float16"},
            timing={"total_seconds": 1, "model_load_seconds": 0, "inference_seconds": 1},
        )

    monkeypatch.setattr("voicedetecthub.batch.transcribe", fake_transcribe)

    result = transcribe_batch([audio], settings=settings, backend=Backend.KAGGLE, model=WhisperModel.TINY)
    assert result.succeeded == 1
    assert result.outcomes[0].result.text == "hi"
