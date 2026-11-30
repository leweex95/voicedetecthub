import pytest

from voicedetecthub.config import Settings
from voicedetecthub.engine import transcribe
from voicedetecthub.errors import MediaError
from voicedetecthub.schemas import Backend, TranscriptionRequest


@pytest.mark.slow
@pytest.mark.network
def test_local_transcribe_silence(silence_wav, tmp_path):
    settings = Settings.from_env({}).with_overrides(local_model="tiny", device="cpu", jobs_dir=tmp_path / "jobs")
    request = TranscriptionRequest(
        input=silence_wav,
        backend=Backend.LOCAL,
        model="tiny",
        language="en",
        vad_filter=True,
    )
    result = transcribe(request, settings=settings)
    assert result.backend is Backend.LOCAL
    assert result.model.value == "tiny"
    assert result.duration_seconds == pytest.approx(1.0, abs=0.1)
    assert result.text == ""
    assert any("No speech detected" in warning for warning in result.warnings)
    assert result.segments == []
    assert result.runtime.device == "cpu"
    assert result.timing.inference_seconds >= 0


@pytest.mark.slow
@pytest.mark.network
def test_local_transcribe_short_sine(sine_wav, tmp_path):
    settings = Settings.from_env({}).with_overrides(local_model="tiny", device="cpu", jobs_dir=tmp_path / "jobs")
    request = TranscriptionRequest(input=sine_wav, backend=Backend.LOCAL, model="tiny")
    result = transcribe(request, settings=settings)
    assert result.source_name == sine_wav.name
    assert len(result.source_sha256) == 64
    assert result.duration_seconds == pytest.approx(1.0, abs=0.1)


def test_local_corrupt_media_raises(corrupt_file, tmp_path):
    settings = Settings.from_env({}).with_overrides(jobs_dir=tmp_path / "jobs")
    request = TranscriptionRequest(input=corrupt_file, backend=Backend.LOCAL, model="tiny")
    with pytest.raises(MediaError):
        transcribe(request, settings=settings)
