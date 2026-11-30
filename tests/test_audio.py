from pathlib import Path

import pytest

from voicedetecthub.audio import (
    SUPPORTED_EXTENSIONS,
    extract_audio,
    prepare_remote_input,
    probe_media,
    sha256_file,
)
from voicedetecthub.errors import CorruptMediaError, MediaTooLargeError, UnsupportedMediaError


def test_probe_supported_wav(silence_wav, tmp_path):
    info = probe_media(silence_wav, max_bytes=10_000_000, max_duration_seconds=10)
    assert info.duration_seconds == pytest.approx(1.0, abs=0.05)
    assert info.sample_rate == 16000
    assert info.channels == 1
    assert info.has_video is False
    assert info.size_bytes > 0


def test_probe_corrupt_file(corrupt_file):
    with pytest.raises(CorruptMediaError):
        probe_media(corrupt_file, max_bytes=10_000_000, max_duration_seconds=10)


def test_probe_unsupported_extension(tmp_path):
    path = tmp_path / "file.txt"
    path.write_text("hello")
    with pytest.raises(UnsupportedMediaError):
        probe_media(path, max_bytes=10_000_000, max_duration_seconds=10)


def test_probe_size_limit(silence_wav):
    with pytest.raises(MediaTooLargeError):
        probe_media(silence_wav, max_bytes=10, max_duration_seconds=10)


def test_probe_duration_limit(silence_wav):
    with pytest.raises(MediaTooLargeError):
        probe_media(silence_wav, max_bytes=10_000_000, max_duration_seconds=0.1)


def test_sha256_file_matches_hashlib(silence_wav):
    import hashlib

    expected = hashlib.sha256(silence_wav.read_bytes()).hexdigest()
    assert sha256_file(silence_wav) == expected


def test_extract_audio_writes_valid_wav(silence_wav, tmp_path):
    destination = tmp_path / "extracted.wav"
    result = extract_audio(silence_wav, destination)
    assert result == destination
    assert destination.is_file()
    info = probe_media(destination, max_bytes=10_000_000, max_duration_seconds=10)
    assert info.sample_rate == 16000
    assert info.channels == 1


def test_prepare_remote_input_audio_does_not_convert(silence_wav, tmp_path):
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    info = probe_media(silence_wav, max_bytes=10_000_000, max_duration_seconds=10)
    path, extracted = prepare_remote_input(silence_wav, info, work_dir, job_id="job12345")
    assert path == silence_wav
    assert extracted is False
    assert not any(work_dir.iterdir())


def test_supported_extensions_include_required_formats():
    for suffix in (".wav", ".mp3", ".flac", ".m4a", ".ogg", ".mp4"):
        assert suffix in SUPPORTED_EXTENSIONS
