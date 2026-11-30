"""Self-contained Whisper runner template for Kaggle.

Generic deployment, polling, cancellation and artifact retrieval are handled by
``kaggle-gpu-connector``. This template only installs the inference runtime and
performs ASR. Audio is read from the mounted private input dataset; it is never
embedded in this source.
"""

REQUEST_JSON = None  # Replaced with the per-request payload before Kaggle upload.

import base64
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

request = json.loads(REQUEST_JSON)
job_id = request["job_id"]
run_nonce = request["run_nonce"]
model_name = request["model"]
input_filename = request["input_filename"]
expected_input_sha256 = request["input_sha256"]

print("[voicedetecthub] Installing runtime dependencies", flush=True)
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "--quiet",
    "av==18.1.1", "faster-whisper==1.2.1",
    "nvidia-cublas-cu12", "nvidia-cudnn-cu12",
])
print("[voicedetecthub] Runtime dependencies installed", flush=True)

# Kaggle's base image is CUDA 13, while CTranslate2 expects libcublas 12.
import ctypes
import glob

for library in glob.glob("/usr/local/lib/python*/site-packages/nvidia/*/lib/*.so*"):
    if "cublas" in library or "cudnn" in library:
        try:
            ctypes.CDLL(library, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass

import torch

if not torch.cuda.is_available():
    raise RuntimeError("Kaggle runner cannot access CUDA; GPU ASR is unavailable")

print(f"[voicedetecthub] Runtime ready: torch={torch.__version__}, cuda={torch.version.cuda}", flush=True)

# Locate the staged file under the nested Kaggle mount path.
input_root = Path("/kaggle/input")
audio_path = None
for candidate in input_root.rglob(input_filename):
    audio_path = candidate
    break
if audio_path is None or not audio_path.is_file():
    raise RuntimeError(f"Staged input {input_filename!r} was not mounted under /kaggle/input")

actual_input_sha256 = hashlib.sha256(audio_path.read_bytes()).hexdigest()
if actual_input_sha256 != expected_input_sha256:
    raise RuntimeError("Staged input hash mismatch; refusing to transcribe")

from faster_whisper import WhisperModel

started = time.perf_counter()
model = WhisperModel(model_name, device="cuda", compute_type="float16")
model_load_seconds = time.perf_counter() - started

language = request.get("language")
beam_size = int(request.get("beam_size", 5))
vad_filter = bool(request.get("vad_filter", True))
word_timestamps = bool(request.get("word_timestamps", False))

infer_started = time.perf_counter()
segments_iter, info = model.transcribe(
    str(audio_path),
    language=language,
    task="transcribe",
    beam_size=beam_size,
    vad_filter=vad_filter,
    word_timestamps=word_timestamps,
)
segments = []
text_parts = []
for index, segment in enumerate(segments_iter):
    words = []
    for word in getattr(segment, "words", None) or []:
        word_text = (word.word or "").strip()
        if not word_text:
            continue
        words.append(
            {
                "text": word_text,
                "start_seconds": max(0.0, float(word.start)),
                "end_seconds": max(0.0, float(word.end)),
                "probability": float(word.probability) if word.probability is not None else None,
            }
        )
    if not (segment.text or "").strip() and not words:
        continue
    segments.append(
        {
            "id": index,
            "start_seconds": max(0.0, float(segment.start)),
            "end_seconds": max(0.0, float(segment.end)),
            "text": segment.text or "",
            "words": words,
        }
    )
    text_parts.append(segment.text or "")
infer_seconds = time.perf_counter() - infer_started

text = "".join(text_parts).strip()
warnings = []
if not text:
    warnings.append("No speech detected; the transcript is empty.")

result = {
    "schema_version": 1,
    "job_id": job_id,
    "run_nonce": run_nonce,
    "backend": "kaggle",
    "model": model_name,
    "task": "transcribe",
    "input_filename": input_filename,
    "input_sha256": actual_input_sha256,
    "duration_seconds": float(getattr(info, "duration", 0.0) or 0.0),
    "detected_language": getattr(info, "language", None),
    "language_probability": getattr(info, "language_probability", None),
    "segments": segments,
    "text": text,
    "warnings": warnings,
    "runtime": {
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "platform": sys.platform,
        "device": "cuda",
        "compute_type": "float16",
        "gpu_name": torch.cuda.get_device_name(0),
        "cuda_version": torch.version.cuda,
        "faster_whisper_version": None,
    },
    "timing": {
        "total_seconds": model_load_seconds + infer_seconds,
        "model_load_seconds": model_load_seconds,
        "inference_seconds": infer_seconds,
    },
}

result_path = Path("voicedetecthub_result.json")
result_path.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2), encoding="utf-8")

completion = {
    "job_id": job_id,
    "run_nonce": run_nonce,
    "result_sha256": hashlib.sha256(result_path.read_bytes()).hexdigest(),
    "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}
Path("voicedetecthub_completion.json").write_text(
    json.dumps(completion, sort_keys=True), encoding="utf-8"
)
print("[voicedetecthub] Transcription complete", flush=True)
