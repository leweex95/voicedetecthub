"""Local faster-whisper execution backend."""

from __future__ import annotations

from pathlib import Path

from ..audio import MediaInfo
from ..config import Settings
from ..providers.whisper import FasterWhisperProvider
from ..schemas import TranscriptionRequest, TranscriptionResult


class LocalBackend:
    name = "local"

    def transcribe(
        self,
        audio_path: Path,
        request: TranscriptionRequest,
        *,
        job_id: str,
        media: MediaInfo,
        source_sha256: str,
        settings: Settings | None = None,
    ) -> TranscriptionResult:
        provider = FasterWhisperProvider(request.resolved_model, request.device)
        try:
            from ..providers.base import TranscriptionContext

            return provider.transcribe(
                audio_path,
                request,
                TranscriptionContext(job_id=job_id, media=media, source_sha256=source_sha256),
            )
        finally:
            provider.unload()
