"""Opt-in live Kaggle transcription smoke test (VDH-013).

Run with: pytest -m live -s tests/live/test_kaggle_transcription_smoke.py
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
import wave
from pathlib import Path

import pytest

try:
    import kaggle  # noqa: F401
except (ImportError, SystemExit):
    pytest.skip("kaggle optional dependency is unavailable", allow_module_level=True)
pytest.importorskip("kaggle_connector")
from kaggle import api as kaggle_api
from kaggle_connector import DatasetManager, JobManager
from kaggle_connector.jobs import Accelerator

pytestmark = [pytest.mark.live, pytest.mark.network]


def _synthetic_wav(path: Path) -> bytes:
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\x00\x00" * 16000)
    return path.read_bytes()


def test_live_kaggle_transcription_smoke(tmp_path):
    username = None
    from kaggle_connector import get_kaggle_username

    username = get_kaggle_username()
    job_id = "vdh" + uuid.uuid4().hex[:12]
    dataset_slug = f"vdh-smoke-{uuid.uuid4().hex[:10]}"
    kernel_slug = f"vdh-smoke-{uuid.uuid4().hex[:10]}"
    dataset_id = f"{username}/{dataset_slug}"
    kernel_id = f"{username}/{kernel_slug}"

    input_path = tmp_path / "smoke_input.wav"
    input_bytes = _synthetic_wav(input_path)
    input_sha256 = hashlib.sha256(input_bytes).hexdigest()

    work_dir = tmp_path / "kernel_work"
    work_dir.mkdir()
    output_dir = tmp_path / "kernel_output"
    output_dir.mkdir()

    dataset_manager = DatasetManager()
    job_manager = JobManager(kernel_id)
    dataset_deleted = False
    kernel_deleted = False
    result_payload = None
    dataset_statuses: list[str] = []
    staged = False
    deployed = False

    try:
        staged = dataset_manager.sync_dataset(dataset_id, [input_path], version_notes="VDH-013 smoke")
        assert staged is True
        for _ in range(24):
            try:
                status = kaggle_api.dataset_status(dataset_id)
            except Exception as exc:
                status = f"error: {exc}"
            dataset_statuses.append(status)
            if "ready" in str(status).lower() or "complete" in str(status).lower():
                break
            time.sleep(5)
        else:
            raise AssertionError(f"dataset not ready: {dataset_statuses}")

        runner_path = work_dir / "runner.py"
        runner_path.write_text(
            f"""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

print("Installing faster-whisper", flush=True)
subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "av==18.1.1", "faster-whisper==1.2.1", "nvidia-cublas-cu12", "nvidia-cudnn-cu12"])
print("faster-whisper installed", flush=True)

# Kaggle's base image is CUDA 13, while CTranslate2 expects libcublas 12.
import ctypes
import glob
import subprocess
find_result = subprocess.run(["find", "/usr", "-name", "libcublas.so.12*", "-type", "f"], capture_output=True, text=True)
print("FIND LIBCUBLAS:", find_result.stdout, find_result.stderr, flush=True)
# Try to preload any found
for line in find_result.stdout.splitlines():
    line = line.strip()
    if not line:
        continue
    try:
        ctypes.CDLL(line, mode=ctypes.RTLD_GLOBAL)
        print("preloaded", line, flush=True)
    except OSError as exc:
        print("preload failed", line, exc, flush=True)
# Also inspect nvidia dirs
ls_result = subprocess.run(["ls", "-la", "/usr/local/lib/python3.13/site-packages/nvidia"], capture_output=True, text=True)
print("NVIDIA DIR:", ls_result.stdout, ls_result.stderr, flush=True)

import torch
import av
print("AV VERSION:", av.__version__, flush=True)
from faster_whisper import WhisperModel

INPUT_ROOT = Path("/kaggle/input")
EXPECTED_FILE = "smoke_input.wav"
audio_path = None
for candidate in INPUT_ROOT.rglob(EXPECTED_FILE):
    audio_path = candidate
    break
assert audio_path is not None and audio_path.is_file(), "staged audio not mounted"

started = time.perf_counter()
model = WhisperModel("tiny", device="cuda", compute_type="float16")
load_seconds = time.perf_counter() - started
assert torch.cuda.is_available(), "CUDA unavailable"

infer_started = time.perf_counter()
segments, info = model.transcribe(str(audio_path), language="en")
segment_list = []
for index, segment in enumerate(segments):
    segment_list.append({{
        "id": index,
        "start_seconds": float(segment.start),
        "end_seconds": float(segment.end),
        "text": segment.text,
    }})
infer_seconds = time.perf_counter() - infer_started

result = {{
    "job_id": {job_id!r},
    "dataset_id": {dataset_id!r},
    "audio_path": str(audio_path),
    "input_sha256": hashlib.sha256(audio_path.read_bytes()).hexdigest(),
    "input_size_bytes": audio_path.stat().st_size,
    "cuda_available": bool(torch.cuda.is_available()),
    "gpu_name": torch.cuda.get_device_name(0),
    "torch_version": torch.__version__,
    "cuda_version": torch.version.cuda,
    "faster_whisper_device": "cuda",
    "detected_language": getattr(info, "language", None),
    "language_probability": getattr(info, "language_probability", None),
    "duration_seconds": getattr(info, "duration", None),
    "segment_count": len(segment_list),
    "segments": segment_list,
    "text": "".join(item["text"] for item in segment_list).strip(),
    "load_seconds": load_seconds,
    "infer_seconds": infer_seconds,
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}}
Path("transcription_result.json").write_text(json.dumps(result), encoding="utf-8")
print("VDH transcription smoke complete", flush=True)
""",
            encoding="utf-8",
        )

        job_manager.kernel_id = kernel_id
        job_manager.create_metadata(
            dest_dir=str(work_dir),
            kernel_id=kernel_id,
            code_file="runner.ipynb",
            accelerator=Accelerator.NVIDIA_T4_X2.value,
            dataset_sources=[dataset_id],
            enable_gpu=True,
            enable_internet=True,
        )
        job_manager.python_to_notebook(str(runner_path), str(work_dir / "runner.ipynb"))

        deployed = job_manager.deploy(
            str(work_dir),
            wait=True,
            max_concurrent=2,
            timeout_min=10,
            kernel_id=kernel_id,
            accelerator=Accelerator.NVIDIA_T4_X2,
            dataset_sources=[dataset_id],
            enable_gpu=True,
            enable_internet=True,
        )
        assert deployed is True
        deployed = True

        status = job_manager.wait_until_complete(
            poll_interval_seconds=15,
            queued_timeout_seconds=600,
            unknown_timeout_seconds=120,
        )
        if status.lower() != "complete":
            try:
                print("KERNEL LOGS:\n" + job_manager.get_logs())
            except Exception as exc:
                print("Could not fetch kernel logs:", exc)
        assert status.lower() == "complete", f"kernel finished with status {status}"

        output_path = job_manager.download_output("transcription_result.json", str(output_dir))
        result_payload = json.loads(output_path.read_text(encoding="utf-8"))
        print("LIVE TRANSCRIPTION RESULT:", json.dumps(result_payload, sort_keys=True))

        assert result_payload["job_id"] == job_id
        assert result_payload["dataset_id"] == dataset_id
        assert result_payload["input_sha256"] == input_sha256
        assert result_payload["cuda_available"] is True
        assert result_payload["gpu_name"], "GPU name missing"
        assert result_payload["faster_whisper_device"] == "cuda"
        assert result_payload["segment_count"] >= 0
        assert result_payload["load_seconds"] >= 0
        assert result_payload["infer_seconds"] >= 0

    finally:
        if deployed and not kernel_deleted:
            try:
                job_manager.cancel()
                kernel_deleted = True
            except Exception as exc:
                print(f"WARNING: kernel cleanup failed for {kernel_id}: {exc}")
        if staged and not dataset_deleted:
            try:
                kaggle_api.dataset_delete(username, dataset_slug, no_confirm=True)
                dataset_deleted = True
            except Exception as exc:
                print(f"WARNING: dataset cleanup failed for {dataset_id}: {exc}")

        print(
            "CLEANUP SUMMARY:",
            json.dumps(
                {
                    "job_id": job_id,
                    "dataset_id": dataset_id,
                    "kernel_id": kernel_id,
                    "dataset_statuses": dataset_statuses,
                    "dataset_deleted": dataset_deleted,
                    "kernel_deleted": kernel_deleted,
                    "gpu_name": (result_payload or {}).get("gpu_name"),
                    "cuda_available": (result_payload or {}).get("cuda_available"),
                },
                sort_keys=True,
            ),
        )
        if (deployed and not kernel_deleted) or (staged and not dataset_deleted):
            pytest.fail("live smoke cleanup did not complete; see CLEANUP SUMMARY")
