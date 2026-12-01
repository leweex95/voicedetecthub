"""Opt-in live long-audio Kaggle GPU test (VDH-015)."""
from __future__ import annotations
import hashlib, json, time, uuid, wave
from pathlib import Path
import pytest
try:
    import kaggle  # noqa: F401
except (ImportError, SystemExit):
    pytest.skip("kaggle optional dependency is unavailable", allow_module_level=True)
pytest.importorskip("kaggle_connector")
from kaggle import api as kaggle_api
from kaggle_connector import DatasetManager, JobManager, get_kaggle_username
from kaggle_connector.jobs import Accelerator
pytestmark = [pytest.mark.live, pytest.mark.network]

def _wav(path, seconds):
    with wave.open(str(path), "wb") as a:
        a.setnchannels(1); a.setsampwidth(2); a.setframerate(16000)
        a.writeframes(b"\x00\x00" * (16000 * seconds))
    return path.read_bytes()

def test_live_long_audio_gpu(tmp_path):
    username = get_kaggle_username()
    job_id = "vdh" + uuid.uuid4().hex[:12]
    dataset_slug = f"vdh-long-{uuid.uuid4().hex[:10]}"
    kernel_slug = f"vdh-long-{uuid.uuid4().hex[:10]}"
    dataset_id = f"{username}/{dataset_slug}"
    kernel_id = f"{username}/{kernel_slug}"
    input_path = tmp_path / "long.wav"
    data = _wav(input_path, 30)
    input_sha = hashlib.sha256(data).hexdigest()
    work = tmp_path / "work"; work.mkdir()
    out = tmp_path / "out"; out.mkdir()
    dm = DatasetManager(); jm = JobManager(kernel_id)
    staged=False; deployed=False; deleted_ds=False; deleted_k=False; result=None; statuses=[]
    try:
        staged = dm.sync_dataset(dataset_id, [input_path], version_notes="VDH-015")
        assert staged
        for _ in range(24):
            try: st = kaggle_api.dataset_status(dataset_id)
            except Exception as e: st = f"error: {e}"
            statuses.append(st)
            if "ready" in str(st).lower(): break
            time.sleep(5)
        runner = work / "runner.py"
        runner.write_text(f'''
import hashlib, json, subprocess, sys, time
from pathlib import Path
subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "av==18.1.1", "faster-whisper==1.2.1", "nvidia-cublas-cu12", "nvidia-cudnn-cu12"])
import ctypes, glob, subprocess
for base in ("/usr/local/lib/python3.13/site-packages", "/usr/local/lib/python3.13/dist-packages", "/usr/lib/python3/dist-packages"):
    for lib in glob.glob(base + "/nvidia/*/lib/*.so*"):
        if "cublas" in lib or "cudnn" in lib:
            try:
                ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
                print("preloaded", lib, flush=True)
            except OSError as exc:
                print("preload failed", lib, exc, flush=True)
import torch
from faster_whisper import WhisperModel
audio = None
for c in Path("/kaggle/input").rglob("long.wav"):
    audio = c; break
assert audio is not None
model = WhisperModel("tiny", device="cuda", compute_type="float16")
assert torch.cuda.is_available()
started=time.perf_counter()
segs, info = model.transcribe(str(audio))
segments=[{{"id":i,"start_seconds":float(s.start),"end_seconds":float(s.end),"text":s.text,"words":[]}} for i,s in enumerate(segs)]
infer=time.perf_counter()-started
res={{
 "job_id":{job_id!r},
 "input_sha256":hashlib.sha256(audio.read_bytes()).hexdigest(),
 "duration_seconds":float(getattr(info,"duration",0.0) or 0.0),
 "segment_count":len(segments),
 "cuda_available":bool(torch.cuda.is_available()),
 "gpu_name":torch.cuda.get_device_name(0),
 "infer_seconds":infer,
 "text":"".join(s["text"] for s in segments).strip(),
}}
Path("long_result.json").write_text(json.dumps(res))
print("VDH long audio complete", flush=True)
''', encoding="utf-8")
        jm.kernel_id = kernel_id
        jm.create_metadata(dest_dir=str(work), kernel_id=kernel_id, code_file="runner.ipynb", accelerator=Accelerator.NVIDIA_T4_X2.value, dataset_sources=[dataset_id], enable_gpu=True, enable_internet=True)
        jm.python_to_notebook(str(runner), str(work/"runner.ipynb"))
        deployed = jm.deploy(str(work), wait=True, max_concurrent=2, timeout_min=10, kernel_id=kernel_id, accelerator=Accelerator.NVIDIA_T4_X2, dataset_sources=[dataset_id], enable_gpu=True, enable_internet=True)
        assert deployed
        status = jm.wait_until_complete(poll_interval_seconds=15, queued_timeout_seconds=600, unknown_timeout_seconds=120)
        if str(status).lower() != "complete":
            try:
                print("KERNEL LOGS:\n" + jm.get_logs())
            except Exception as exc:
                print("Could not fetch logs:", exc)
        assert str(status).lower()=="complete", status
        out_path = jm.download_output("long_result.json", str(out))
        result = json.loads(out_path.read_text())
        print("LONG RESULT:", json.dumps(result, sort_keys=True))
        assert result["cuda_available"] is True
        assert result["gpu_name"]
        assert result["input_sha256"] == input_sha
        assert result["duration_seconds"] == pytest.approx(30.0, abs=1.0)
        assert result["infer_seconds"] >= 0
    finally:
        if deployed:
            try: jm.cancel(); deleted_k=True
            except Exception as e: print("WARN kernel cleanup", e)
        if staged:
            try: kaggle_api.dataset_delete(username, dataset_slug, no_confirm=True); deleted_ds=True
            except Exception as e: print("WARN dataset cleanup", e)
        print("LONG CLEANUP", json.dumps({"dataset_deleted":deleted_ds,"kernel_deleted":deleted_k,"statuses":statuses}))
        if (deployed and not deleted_k) or (staged and not deleted_ds):
            pytest.fail("long audio cleanup incomplete")
