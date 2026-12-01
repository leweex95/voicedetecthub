"""Private input staging for the Kaggle backend.

The connector owns the actual Kaggle dataset operations. This module adds the
VoiceDetectHub-specific compatibility handling that is currently missing from
the pinned connector release (notably 403 responses for missing datasets).
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from .audio import extract_audio, probe_media, sha256_file
from .config import Settings
from .errors import StagingError

try:  # pragma: no cover - optional dependency
    from kaggle import api as kaggle_api
except (Exception, SystemExit):  # pragma: no cover
    kaggle_api = None  # type: ignore[assignment]

try:  # pragma: no cover - optional dependency
    from kaggle_connector import DatasetManager, get_kaggle_username
except (Exception, SystemExit):  # pragma: no cover
    DatasetManager = None  # type: ignore[assignment]
    get_kaggle_username = None  # type: ignore[assignment]


@dataclass(frozen=True)
class StagedInput:
    dataset_id: str
    dataset_slug: str
    input_filename: str
    input_sha256: str
    input_size_bytes: int
    work_dir: Path


def _dataset_status(dataset_id: str) -> str | None:
    if kaggle_api is None:
        raise StagingError("Kaggle credentials are not available.")
    try:
        return str(kaggle_api.dataset_status(dataset_id))
    except Exception as exc:
        response = getattr(exc, "response", None)
        status_code = getattr(response, "status_code", None)
        if status_code in (403, 404) or "Forbidden" in str(exc) or "Not Found" in str(exc):
            return None
        raise StagingError(f"Could not query dataset status for {dataset_id}: {exc}") from exc


def stage_private_input(
    media_path: Path,
    settings: Settings,
    *,
    job_id: str,
    work_dir: Path | None = None,
) -> StagedInput:
    """Stage ``media_path`` as a private, uniquely named Kaggle dataset.

    Video is reduced to a 16 kHz mono WAV before staging. The returned filename is
    the name the runner must search for under ``/kaggle/input``.
    """
    if DatasetManager is None or get_kaggle_username is None or kaggle_api is None:
        raise StagingError(
            "Kaggle support is optional. Install voicedetecthub with its kaggle extra.",
            hint="pip install 'voicedetecthub[kaggle]'",
        )

    media = probe_media(
        media_path,
        max_bytes=settings.max_input_bytes,
        max_duration_seconds=settings.max_duration_seconds,
    )
    source_hash = sha256_file(media.path)

    own_work_dir = work_dir is None
    work_dir = Path(work_dir) if work_dir is not None else Path(tempfile.mkdtemp(prefix="vdh-stage-"))
    work_dir.mkdir(parents=True, exist_ok=True)

    suffix = ".wav" if media.has_video else media.path.suffix.lower()
    if suffix not in {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".oga", ".mp4"}:
        suffix = media.path.suffix.lower() or ".bin"
    staged_filename = f"input{suffix}"
    staged_path = work_dir / staged_filename

    if media.has_video:
        extract_audio(media.path, staged_path)
    else:
        # Copy to a safe, predictable name so the runner does not depend on the
        # original (possibly Unicode or shell-hostile) filename.
        staged_path.write_bytes(media.path.read_bytes())

    staged_hash = sha256_file(staged_path)
    staged_size = staged_path.stat().st_size

    username = get_kaggle_username()
    dataset_slug = f"{settings.dataset_prefix}-{job_id[:16]}"
    dataset_id = f"{username}/{dataset_slug}"

    manager = DatasetManager()
    try:
        manager.sync_dataset(dataset_id, [staged_path], version_notes=f"VoiceDetectHub job {job_id}")
    except Exception as exc:
        response = getattr(exc, "response", None)
        status_code = getattr(response, "status_code", None)
        if status_code in (403, 404) or "Forbidden" in str(exc) or "Not Found" in str(exc):
            # Compatibility shim for the pinned connector release.
            meta_dir = work_dir / "dataset_meta"
            meta_dir.mkdir(parents=True, exist_ok=True)
            import json

            (meta_dir / "dataset-metadata.json").write_text(
                json.dumps(
                    {
                        "title": dataset_slug,
                        "id": dataset_id,
                        "licenses": [{"name": "CC0-1.0"}],
                    }
                ),
                encoding="utf-8",
            )
            import shutil

            shutil.copy2(staged_path, meta_dir / staged_path.name)
            kaggle_api.dataset_create_new(folder=str(meta_dir), public=False, quiet=True)
        else:
            raise StagingError(f"Failed to stage private input: {exc}") from exc

    # Wait for readiness.
    for _ in range(60):
        status = _dataset_status(dataset_id)
        if status is None:
            time.sleep(2)
            continue
        if status.lower() in {"ready", "complete", "ok"}:
            break
        time.sleep(5)
    else:
        if not settings.keep_remote_dataset:
            try:
                kaggle_api.dataset_delete(username, dataset_slug, no_confirm=True)
            except Exception:
                pass
        raise StagingError(f"Staged dataset did not become ready: {dataset_id}")

    return StagedInput(
        dataset_id=dataset_id,
        dataset_slug=dataset_slug,
        input_filename=staged_filename,
        input_sha256=staged_hash,
        input_size_bytes=staged_size,
        work_dir=work_dir,
    )
