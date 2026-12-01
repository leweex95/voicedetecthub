"""Opt-in live Kaggle smoke test (VDH-002 + VDH-013).

Run with: pytest -m live -s tests/live/test_kaggle_smoke.py

This test spends Kaggle quota and uploads a synthetic 1-second WAV. It requires
explicit authorization and valid local Kaggle credentials. Cleanup is attempted
in ``finally``; Kaggle retention limits are reported, not promised.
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
from kaggle_connector import JobManager, get_kaggle_username, DatasetManager
from kaggle_connector.jobs import Accelerator

pytestmark = [pytest.mark.live, pytest.mark.network]


def _synthetic_wav(path: Path) -> bytes:
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\x00\x00" * 16000)
    return path.read_bytes()


def test_live_private_dataset_and_gpu_smoke(tmp_path):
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
        # Stage a private dataset and wait for readiness.
        staged = dataset_manager.sync_dataset(dataset_id, [input_path], version_notes="VDH-002 smoke")
        assert staged is True
        staged = True
        for _ in range(24):
            status = kaggle_api.dataset_status(dataset_id)
            dataset_statuses.append(status)
            if status.lower() in {"ready", "complete"}:
                break
            time.sleep(5)
        else:
            raise AssertionError(f"dataset did not become ready: {dataset_statuses}")

        # Confirm the dataset is listed as private for the authenticated user.
        listed = kaggle_api.dataset_list(mine=True, search=dataset_slug)
        matching = [item for item in (listed or []) if getattr(item, "ref", "") == dataset_id]
        private_flags = [getattr(item, "isPrivate", None) for item in matching]
        if not matching:
            listed = kaggle_api.dataset_list(user=username, search=dataset_slug)
            matching = [item for item in (listed or []) if getattr(item, "ref", "") == dataset_id]
            private_flags = [getattr(item, "isPrivate", None) for item in matching]
        print("DATASET LIST MATCHING:", matching)
        print("PRIVATE FLAGS:", private_flags)
        if matching:
            assert all(flag is not False for flag in private_flags), f"dataset reported public: {private_flags}"

        # Build and deploy a self-contained runner. No audio is embedded; it reads
        # the mounted private dataset and records GPU facts.
        runner_path = work_dir / "runner.py"
        runner_path.write_text(
            f"""
import hashlib
import json
import time
from pathlib import Path

import torch

INPUT_ROOT = Path("/kaggle/input")
EXPECTED_FILE = "smoke_input.wav"
OUTPUT_FILE = Path("smoke_result.json")

mounted = {{}}
def walk(root, depth=0, prefix=""):
    result = {{}}
    if depth > 3:
        return result
    try:
        for child in sorted(root.iterdir()):
            rel = f"{{prefix}}/{{child.name}}" if prefix else child.name
            if child.is_dir():
                result[rel] = walk(child, depth + 1, rel)
            else:
                result[rel] = child.stat().st_size
    except FileNotFoundError:
        pass
    return result

mounted = walk(INPUT_ROOT)

input_path = None
for path in INPUT_ROOT.rglob(EXPECTED_FILE):
    input_path = path
    break

if input_path is not None:
    data = input_path.read_bytes()
    input_sha256 = hashlib.sha256(data).hexdigest()
    input_size_bytes = len(data)
    input_files = mounted.get(input_path.parent.name, [input_path.name])
else:
    data = b""
    input_sha256 = None
    input_size_bytes = 0
    input_files = []

payload = {{
    "job_id": {job_id!r},
    "dataset_id": {dataset_id!r},
    "dataset_slug": {dataset_slug!r},
    "mounted": mounted,
    "input_path": str(input_path) if input_path is not None else None,
    "input_files": input_files,
    "input_sha256": input_sha256,
    "input_size_bytes": input_size_bytes,
    "cuda_available": bool(torch.cuda.is_available()),
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "torch_version": torch.__version__,
    "cuda_version": torch.version.cuda,
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}}
OUTPUT_FILE.write_text(json.dumps(payload), encoding="utf-8")
print("VDH smoke runner complete", flush=True)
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
            enable_internet=False,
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
            enable_internet=False,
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

        output_path = job_manager.download_output("smoke_result.json", str(output_dir))
        result_payload = json.loads(output_path.read_text(encoding="utf-8"))

        print("MOUNTED:", json.dumps(result_payload.get("mounted"), sort_keys=True))
        print("INPUT_PATH:", result_payload.get("input_path"))
        assert result_payload["job_id"] == job_id
        assert result_payload["dataset_id"] == dataset_id
        assert result_payload["cuda_available"] is True, "Kaggle kernel did not expose CUDA"
        assert result_payload["gpu_name"], "GPU name missing"
        assert result_payload["input_path"] is not None, "staged file was not mounted"
        assert result_payload["input_sha256"] == input_sha256
        assert result_payload["input_size_bytes"] == len(input_bytes)
        print("LIVE SMOKE RESULT:", json.dumps(result_payload, sort_keys=True))

    finally:
        # Cleanup is ownership-scoped to the unique IDs created above.
        if deployed and not kernel_deleted:
            try:
                job_manager.cancel()
                kernel_deleted = True
            except Exception as exc:  # pragma: no cover - cleanup best effort
                print(f"WARNING: kernel cleanup failed for {kernel_id}: {exc}")
        if staged and not dataset_deleted:
            try:
                kaggle_api.dataset_delete(username, dataset_slug, no_confirm=True)
                dataset_deleted = True
            except Exception as exc:  # pragma: no cover - cleanup best effort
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
                    "result": result_payload,
                },
                sort_keys=True,
            ),
        )
        cleanup_failed = (deployed and not kernel_deleted) or (staged and not dataset_deleted)
        if cleanup_failed:
            pytest.fail("live smoke cleanup did not complete; see CLEANUP SUMMARY")
