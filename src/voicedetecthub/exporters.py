"""Canonical JSON and local TXT/SRT/VTT exporters.

Exports are generated locally from the validated canonical result. Remote jobs
return JSON plus a completion manifest only.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from .errors import ExportError
from .schemas import OutputFormat, TranscriptionResult


def canonical_json(result: TranscriptionResult) -> str:
    """Stable, Unicode-preserving JSON with a trailing newline."""
    payload = result.model_dump(mode="json")
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"


def _timestamp(seconds: float, *, separator: str) -> str:
    total_ms = max(0, int(round(float(seconds) * 1000)))
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{separator}{millis:03d}"


def _clean_cue_text(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    return normalized


def to_txt(result: TranscriptionResult) -> str:
    text = result.text.rstrip()
    return f"{text}\n" if text else ""


def to_srt(result: TranscriptionResult) -> str:
    blocks: list[str] = []
    for index, segment in enumerate(result.segments, start=1):
        text = _clean_cue_text(segment.text)
        if not text:
            continue
        blocks.append(
            f"{index}\n"
            f"{_timestamp(segment.start_seconds, separator=',')} --> "
            f"{_timestamp(segment.end_seconds, separator=',')}\n"
            f"{text}"
        )
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def to_vtt(result: TranscriptionResult) -> str:
    blocks: list[str] = ["WEBVTT"]
    for segment in result.segments:
        text = _clean_cue_text(segment.text)
        if not text:
            continue
        blocks.append(
            f"{_timestamp(segment.start_seconds, separator='.')} --> "
            f"{_timestamp(segment.end_seconds, separator='.')}\n"
            f"{text}"
        )
    return "\n\n".join(blocks) + "\n"


def render(result: TranscriptionResult, output_format: OutputFormat | str) -> str:
    fmt = OutputFormat(output_format)
    if fmt is OutputFormat.JSON:
        return canonical_json(result)
    if fmt is OutputFormat.TXT:
        return to_txt(result)
    if fmt is OutputFormat.SRT:
        return to_srt(result)
    if fmt is OutputFormat.VTT:
        return to_vtt(result)
    raise ExportError(f"Unsupported output format: {fmt}")  # pragma: no cover


def write_atomic(path: Path, content: str) -> Path:
    """Write UTF-8 content atomically in the destination directory."""
    destination = Path(path).expanduser()
    if destination.exists() and destination.is_dir():
        raise ExportError(f"Output path is a directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, destination)
        return destination
    except OSError as exc:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise ExportError(f"Failed to write {destination}: {exc}") from exc


def export(result: TranscriptionResult, output_format: OutputFormat | str, output: Path | None = None) -> str:
    """Render an export and optionally write it atomically."""
    content = render(result, output_format)
    if output is not None:
        write_atomic(output, content)
    return content
