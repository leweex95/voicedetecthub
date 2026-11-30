"""faster-whisper adapter. Heavy imports and model loads happen only on use."""

from __future__ import annotations

import importlib.metadata
import platform
import sys
import time
from pathlib import Path
from typing import Any

from ..errors import LocalBackendError
from ..schemas import (
    Backend,
    Device,
    RuntimeInfo,
    Segment,
    SegmentWord,
    Task,
    TimingMetadata,
    TranscriptionRequest,
    TranscriptionResult,
    WhisperModel,
)
from .base import TranscriptionContext


class FasterWhisperProvider:
    name = "faster-whisper"

    def __init__(self, model: WhisperModel, device: Device) -> None:
        self.model_name = model
        self.device = device
        self.compute_type = "float16" if device is Device.CUDA else "int8"
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            import ctranslate2
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise LocalBackendError(
                "The local backend needs faster-whisper, which is not installed.",
                hint="Install it with: pip install 'voicedetecthub[local]'.",
            ) from exc

        if self.device is Device.CUDA:
            try:
                device_count = ctranslate2.get_cuda_device_count()
            except Exception as exc:  # pragma: no cover - depends on runtime
                raise LocalBackendError(f"Could not query CUDA devices: {exc}") from exc
            if device_count < 1:
                raise LocalBackendError(
                    "CUDA was requested but no CUDA device is available; refusing to fall back to CPU.",
                    hint="Use --device cpu for local CPU inference.",
                )
            try:
                supported = ctranslate2.get_supported_compute_types("cuda")
            except Exception:  # pragma: no cover - older CTranslate2
                supported = {self.compute_type}
            if self.compute_type not in supported:
                raise LocalBackendError(
                    f"CUDA device does not support {self.compute_type}; supported types: {sorted(supported)}"
                )

        try:
            self._model = WhisperModel(
                self.model_name.value,
                device=self.device.value,
                compute_type=self.compute_type,
                device_index=0,
            )
        except Exception as exc:
            raise LocalBackendError(
                f"Failed to load Whisper model '{self.model_name.value}' on {self.device.value}: {exc}",
                hint="Check the model name, available disk space and (for CUDA) the CTranslate2/CUDA runtime.",
            ) from exc
        return self._model

    @staticmethod
    def _version(distribution: str) -> str | None:
        try:
            return importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            return None

    def _runtime(self, model: Any) -> RuntimeInfo:
        gpu_name = None
        cuda_version = None
        if self.device is Device.CUDA:
            try:  # torch is optional; CTranslate2 does not expose the device name.
                import torch

                if torch.cuda.is_available():
                    gpu_name = torch.cuda.get_device_name(0)
                    cuda_version = torch.version.cuda
            except ImportError:
                pass
        try:
            import ctranslate2

            ctranslate2_version = getattr(ctranslate2, "__version__", None)
        except ImportError:  # pragma: no cover - faster-whisper depends on it
            ctranslate2_version = None
        return RuntimeInfo(
            python_version=platform.python_version(),
            platform=platform.platform(),
            device=self.device.value,
            compute_type=self.compute_type,
            faster_whisper_version=self._version("faster-whisper"),
            ctranslate2_version=ctranslate2_version,
            gpu_name=gpu_name,
            cuda_version=cuda_version,
        )

    def transcribe(
        self,
        audio_path: Path,
        request: TranscriptionRequest,
        context: TranscriptionContext,
    ) -> TranscriptionResult:
        started = time.perf_counter()
        model = self._load()
        loaded_at = time.perf_counter()

        try:
            segment_iter, info = model.transcribe(
                str(audio_path),
                language=request.language,
                task=request.task.value,
                beam_size=request.beam_size,
                vad_filter=request.vad_filter,
                word_timestamps=request.word_timestamps,
            )
        except Exception as exc:
            raise LocalBackendError(
                f"Whisper inference failed for {context.media.path.name}: {exc}",
                hint="Verify the file decodes, then retry with --device cpu if the GPU runtime is unstable.",
            ) from exc

        segments: list[Segment] = []
        text_parts: list[str] = []
        for index, segment in enumerate(segment_iter):
            text = segment.text or ""
            words: list[SegmentWord] = []
            for word in getattr(segment, "words", None) or []:
                word_text = (word.word or "").strip()
                if not word_text:
                    continue
                words.append(
                    SegmentWord(
                        text=word_text,
                        start_seconds=max(0.0, float(word.start)),
                        end_seconds=max(0.0, float(word.end)),
                        probability=float(word.probability) if word.probability is not None else None,
                    )
                )
            if not text.strip() and not words:
                continue
            segments.append(
                Segment(
                    id=index,
                    start_seconds=max(0.0, float(segment.start)),
                    end_seconds=max(0.0, float(segment.end)),
                    text=text,
                    words=words,
                )
            )
            text_parts.append(text)

        finished = time.perf_counter()
        text = "".join(text_parts).strip()
        warnings: list[str] = []
        if not text:
            warnings.append("No speech detected; the transcript is empty.")

        return TranscriptionResult(
            job_id=context.job_id,
            backend=Backend.LOCAL,
            model=self.model_name,
            task=Task.TRANSCRIBE,
            source_name=context.media.path.name,
            source_sha256=context.source_sha256,
            source_size_bytes=context.media.size_bytes,
            duration_seconds=context.media.duration_seconds,
            detected_language=getattr(info, "language", None),
            language_probability=getattr(info, "language_probability", None),
            segments=segments,
            text=text,
            warnings=warnings,
            runtime=self._runtime(model),
            timing=TimingMetadata(
                total_seconds=max(0.0, finished - started),
                model_load_seconds=max(0.0, loaded_at - started),
                inference_seconds=max(0.0, finished - loaded_at),
            ),
        )

    def unload(self) -> None:
        self._model = None


def _python_version() -> str:  # pragma: no cover - convenience for diagnostics
    return sys.version.split()[0]
