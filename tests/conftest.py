"""Shared test fixtures."""

import math
import struct
import wave
from pathlib import Path

import pytest


@pytest.fixture
def sine_wav(tmp_path: Path) -> Path:
    path = tmp_path / "sine.wav"
    sample_rate = 16000
    duration = 1.0
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(sample_rate)
        frames = bytearray()
        for i in range(int(sample_rate * duration)):
            value = int(16000 * math.sin(2 * math.pi * 440 * i / sample_rate))
            frames.extend(struct.pack("<h", value))
        audio.writeframes(frames)
    return path


@pytest.fixture
def silence_wav(tmp_path: Path) -> Path:
    path = tmp_path / "silence.wav"
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\x00\x00" * 16000)
    return path


@pytest.fixture
def corrupt_file(tmp_path: Path) -> Path:
    path = tmp_path / "broken.wav"
    path.write_bytes(b"not a wav file")
    return path
