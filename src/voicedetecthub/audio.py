"""Media probing, validation and audio-only extraction.

PyAV is imported lazily so that ``import voicedetecthub`` stays lightweight and
never downloads a model. Raw media is never copied into notebook source.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from .errors import (
    CorruptMediaError,
    MediaNotFoundError,
    MediaTooLargeError,
    MediaToolUnavailableError,
    UnsupportedMediaError,
)

SUPPORTED_EXTENSIONS = frozenset({".wav", ".mp3", ".flac", ".m4a", ".ogg", ".oga", ".mp4"})
_SAFE_STEM = re.compile(r"[^A-Za-z0-9._-]+")
_CHUNK_SIZE = 1024 * 1024


@dataclass(frozen=True)
class MediaInfo:
    path: Path
    size_bytes: int
    duration_seconds: float
    sample_rate: int | None
    channels: int | None
    codec: str | None
    container_format: str
    has_video: bool


def _av():
    try:
        import av
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise MediaToolUnavailableError(
            "Media inspection needs PyAV, which is not installed.",
            hint="Install the local or kaggle extra: pip install 'voicedetecthub[local]' or 'voicedetecthub[kaggle]'.",
        ) from exc
    return av


def safe_stem(name: str, *, fallback: str = "audio", max_length: int = 80) -> str:
    """Return a filesystem-safe stem without trusting the original name."""
    stem = Path(name).stem
    cleaned = _SAFE_STEM.sub("_", stem).strip("._-")
    if not cleaned:
        cleaned = fallback
    return cleaned[:max_length]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _duration_seconds(container, av_module) -> float:
    if container.duration is not None and container.duration > 0:
        return float(container.duration) / av_module.time_base
    durations = []
    for stream in container.streams:
        if stream.duration is not None and stream.time_base is not None:
            durations.append(float(stream.duration * stream.time_base))
    return max(durations, default=0.0)


def probe_media(path: Path, *, max_bytes: int, max_duration_seconds: float) -> MediaInfo:
    """Validate that ``path`` is a readable, decodable audio/video file.

    Rejects missing, oversized, unsupported, encrypted/corrupt and video-only
    inputs with actionable errors. The first audio frame is decoded to catch
    files whose headers look valid but whose payload is not decodable.
    """
    media_path = Path(path).expanduser()
    if not media_path.exists():
        raise MediaNotFoundError(f"Input file does not exist: {media_path}")
    if not media_path.is_file():
        raise UnsupportedMediaError(f"Input path is not a regular file: {media_path}")

    suffix = media_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UnsupportedMediaError(
            f"Unsupported input format '{suffix or '(none)'}'. Supported formats: {supported}."
        )

    size_bytes = media_path.stat().st_size
    if size_bytes <= 0:
        raise CorruptMediaError(f"Input file is empty: {media_path}")
    if size_bytes > max_bytes:
        raise MediaTooLargeError(
            f"Input file is {size_bytes} bytes, above the configured limit of {max_bytes} bytes."
        )

    av = _av()
    try:
        with av.open(str(media_path)) as container:
            audio_streams = list(container.streams.audio)
            if not audio_streams:
                raise UnsupportedMediaError(
                    "The file has no audio stream. Video-only files cannot be transcribed."
                )
            stream = audio_streams[0]
            duration = _duration_seconds(container, av)
            if duration <= 0:
                raise CorruptMediaError(
                    "The audio duration could not be determined; the file may be truncated or use an unsupported container."
                )
            if duration > max_duration_seconds:
                raise MediaTooLargeError(
                    f"Audio duration {duration:.1f}s exceeds the configured limit of "
                    f"{max_duration_seconds:.1f}s."
                )

            # Decode one frame to prove the payload is actually readable.
            for _frame in container.decode(audio=0):
                break
            else:
                raise CorruptMediaError("No audio frame could be decoded; the file may be encrypted or corrupt.")

            format_names = []
            if container.format is not None:
                format_names = [str(name) for name in container.format.name.split(",") if name]
            return MediaInfo(
                path=media_path,
                size_bytes=size_bytes,
                duration_seconds=float(duration),
                sample_rate=int(stream.rate) if stream.rate else None,
                channels=int(stream.channels) if stream.channels else None,
                codec=stream.codec_context.name if stream.codec_context is not None else None,
                container_format=",".join(format_names) or "unknown",
                has_video=bool(container.streams.video),
            )
    except (MediaTooLargeError, UnsupportedMediaError, CorruptMediaError):
        raise
    except Exception as exc:  # PyAV raises several FFmpeg-specific error types.
        raise CorruptMediaError(
            f"Could not read audio from {media_path.name}: {exc}",
            hint="The file may be encrypted, truncated or not a real media file.",
        ) from exc


def extract_audio(input_path: Path, output_path: Path, *, sample_rate: int = 16000) -> Path:
    """Extract the first audio stream to mono 16-bit PCM WAV.

    Used for video containers so that video bytes are never uploaded. The
    original timeline is preserved; no silence trimming is performed.
    """
    av = _av()
    source = Path(input_path).expanduser()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    try:
        with av.open(str(source)) as container:
            if not container.streams.audio:
                raise UnsupportedMediaError("The file has no audio stream to extract.")
            resampler = av.AudioResampler(format="s16", layout="mono", rate=sample_rate)
            with av.open(str(destination), mode="w", format="wav") as output:
                out_stream = output.add_stream("pcm_s16le", rate=sample_rate, layout="mono")
                for frame in container.decode(audio=0):
                    for out_frame in resampler.resample(frame):
                        for packet in out_stream.encode(out_frame):
                            output.mux(packet)
                for out_frame in resampler.resample(None):
                    for packet in out_stream.encode(out_frame):
                        output.mux(packet)
                for packet in out_stream.encode(None):
                    output.mux(packet)
    except (UnsupportedMediaError,):
        raise
    except Exception as exc:
        raise CorruptMediaError(
            f"Failed to extract audio from {source.name}: {exc}",
            hint="Try converting the file to WAV or FLAC with a trusted tool first.",
        ) from exc
    return destination


def prepare_remote_input(input_path: Path, info: MediaInfo, work_dir: Path, *, job_id: str) -> tuple[Path, bool]:
    """Return the file to stage remotely and whether it was extracted.

    Audio-only files are staged as-is to avoid an unnecessary lossy conversion.
    Video containers are reduced to a 16 kHz mono WAV so video is not uploaded.
    """
    if not info.has_video:
        return Path(input_path), False
    destination = Path(work_dir) / f"{safe_stem(job_id, fallback='audio')}.wav"
    return extract_audio(input_path, destination), True
