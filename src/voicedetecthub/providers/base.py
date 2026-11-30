"""Small explicit provider interface; no plugin discovery framework."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ..audio import MediaInfo
from ..schemas import TranscriptionRequest, TranscriptionResult


@dataclass(frozen=True)
class TranscriptionContext:
    job_id: str
    media: MediaInfo
    source_sha256: str


class ASRProvider(Protocol):
    name: str

    def transcribe(
        self,
        audio_path: Path,
        request: TranscriptionRequest,
        context: TranscriptionContext,
    ) -> TranscriptionResult: ...
