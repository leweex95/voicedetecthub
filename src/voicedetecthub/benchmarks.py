"""Quality and performance benchmark helpers for VoiceDetectHub.

This module provides deterministic, dependency-light metrics (WER, CER, RTF,
timestamp checks and peak-memory capture) plus a small benchmark runner that
executes a list of cases through an injectable transcription function.
"""

from __future__ import annotations

import csv
import ctypes
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from pydantic import BaseModel, ConfigDict, Field

from .schemas import TIMESTAMP_TOLERANCE_SECONDS, TranscriptionRequest, TranscriptionResult, WhisperModel, Backend


__all__ = [
    "normalize_text",
    "levenshtein_distance",
    "word_error_rate",
    "character_error_rate",
    "wer",
    "cer",
    "real_time_factor",
    "rtf",
    "compute_rtf",
    "inference_rtf",
    "end_to_end_rtf",
    "peak_memory_bytes",
    "peak_rss_bytes",
    "peak_memory_mb",
    "timestamp_violations",
    "detect_silence_hallucination",
    "silence_hallucination",
    "BenchmarkCase",
    "BenchmarkResult",
    "BenchmarkRunner",
    "BenchmarkSuite",
    "run_benchmark_case",
    "run_benchmark_suite",
    "run_benchmarks",
    "summarize_benchmarks",
    "write_benchmark_report",
]


_PUNCTUATION_RE = re.compile(r"[^\w\s]", re.UNICODE)


def normalize_text(text: str | None, *, lowercase: bool = True, remove_punctuation: bool = True) -> str:
    """Normalize transcript text for WER/CER comparisons."""
    value = "" if text is None else str(text)
    if lowercase:
        value = value.casefold()
    if remove_punctuation:
        value = _PUNCTUATION_RE.sub(" ", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def levenshtein_distance(left: Sequence[Any], right: Sequence[Any]) -> int:
    """Return the Levenshtein edit distance between two sequences."""
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)

    previous = list(range(len(right) + 1))
    for i, left_item in enumerate(left, start=1):
        current = [i]
        for j, right_item in enumerate(right, start=1):
            cost = 0 if left_item == right_item else 1
            current.append(
                min(
                    previous[j] + 1,
                    current[-1] + 1,
                    previous[j - 1] + cost,
                )
            )
        previous = current
    return int(previous[-1])


def word_error_rate(
    reference: str | None,
    hypothesis: str | None,
    *,
    normalize: bool = True,
) -> float:
    """Compute word error rate as edit distance divided by reference word count."""
    ref_text = normalize_text(reference) if normalize else ("" if reference is None else str(reference))
    hyp_text = normalize_text(hypothesis) if normalize else ("" if hypothesis is None else str(hypothesis))
    ref_words = ref_text.split()
    hyp_words = hyp_text.split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return levenshtein_distance(ref_words, hyp_words) / len(ref_words)


def character_error_rate(
    reference: str | None,
    hypothesis: str | None,
    *,
    normalize: bool = True,
) -> float:
    """Compute character error rate as edit distance divided by reference char count."""
    ref_text = normalize_text(reference) if normalize else ("" if reference is None else str(reference))
    hyp_text = normalize_text(hypothesis) if normalize else ("" if hypothesis is None else str(hypothesis))
    ref_chars = list(ref_text)
    hyp_chars = list(hyp_text)
    if not ref_chars:
        return 0.0 if not hyp_chars else 1.0
    return levenshtein_distance(ref_chars, hyp_chars) / len(ref_chars)


wer = word_error_rate
cer = character_error_rate


def real_time_factor(elapsed_seconds: float, audio_duration_seconds: float) -> float:
    """Return elapsed_seconds / audio_duration_seconds."""
    if audio_duration_seconds is None or float(audio_duration_seconds) <= 0:
        raise ValueError("audio_duration_seconds must be positive")
    if float(elapsed_seconds) < 0:
        raise ValueError("elapsed_seconds must be non-negative")
    return float(elapsed_seconds) / float(audio_duration_seconds)


def rtf(elapsed_seconds: float, audio_duration_seconds: float) -> float:
    return real_time_factor(elapsed_seconds, audio_duration_seconds)


compute_rtf = real_time_factor
inference_rtf = real_time_factor


def end_to_end_rtf(total_seconds: float, audio_duration_seconds: float) -> float:
    return real_time_factor(total_seconds, audio_duration_seconds)


def _peak_memory_bytes_unix() -> int | None:
    try:
        import resource
    except ImportError:
        return None
    try:
        usage = resource.getrusage(resource.RUSAGE_SELF)
    except (OSError, ValueError, AttributeError):
        return None
    rss = getattr(usage, "ru_maxrss", None)
    if rss is None:
        return None
    rss = int(rss)
    if sys.platform.startswith("linux"):
        return rss * 1024
    return rss


def _peak_memory_bytes_windows() -> int | None:
    if not sys.platform.startswith("win"):
        return None
    try:
        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_uint32),
                ("PageFaultCount", ctypes.c_uint32),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        psapi = ctypes.WinDLL("Psapi.dll")
        kernel32 = ctypes.WinDLL("kernel32.dll")
        handle = kernel32.GetCurrentProcess()
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        get_memory_info = psapi.GetProcessMemoryInfo
        get_memory_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(ProcessMemoryCounters), ctypes.c_uint32]
        get_memory_info.restype = ctypes.c_int
        if get_memory_info(handle, ctypes.byref(counters), counters.cb):
            return int(counters.PeakWorkingSetSize)
    except (OSError, AttributeError, ValueError):
        return None
    return None


def peak_memory_bytes() -> int | None:
    """Best-effort peak RSS of the current process in bytes."""
    if sys.platform.startswith("win"):
        value = _peak_memory_bytes_windows()
        if value is not None:
            return value
    value = _peak_memory_bytes_unix()
    if value is not None:
        return value
    try:  # pragma: no cover - optional dependency
        import psutil

        return int(psutil.Process().memory_info().rss)
    except Exception:
        return None


peak_rss_bytes = peak_memory_bytes


def peak_memory_mb() -> float | None:
    value = peak_memory_bytes()
    if value is None:
        return None
    return value / (1024 * 1024)


def timestamp_violations(
    result: TranscriptionResult,
    *,
    tolerance: float = TIMESTAMP_TOLERANCE_SECONDS,
) -> list[str]:
    """Return human-readable timestamp invariants that the result violates."""
    issues: list[str] = []
    seen_ids: set[int] = set()
    previous_start = -math.inf
    for segment in result.segments:
        if segment.id in seen_ids:
            issues.append(f"duplicate segment id {segment.id}")
        seen_ids.add(segment.id)
        if segment.start_seconds < 0:
            issues.append(f"segment {segment.id} has negative start time")
        if segment.end_seconds < segment.start_seconds:
            issues.append(f"segment {segment.id} ends before it starts")
        if segment.start_seconds < previous_start:
            issues.append(f"segment {segment.id} starts before the previous segment")
        previous_start = max(previous_start, segment.start_seconds)
        if segment.end_seconds > result.duration_seconds + tolerance:
            issues.append(
                f"segment {segment.id} ends at {segment.end_seconds:.3f}s, "
                f"beyond duration {result.duration_seconds:.3f}s plus tolerance"
            )
        for word in segment.words:
            if word.end_seconds > result.duration_seconds + tolerance:
                issues.append(f"segment {segment.id} has a word beyond the media duration")
            if word.end_seconds < word.start_seconds:
                issues.append(f"segment {segment.id} has a word that ends before it starts")
    if result.language_probability is not None and result.detected_language is None:
        issues.append("language_probability requires detected_language")
    return issues


def detect_silence_hallucination(reference_text: str | None, result: TranscriptionResult) -> bool:
    """Heuristic: transcript text exists while the reference transcript is empty."""
    return normalize_text(reference_text) == "" and normalize_text(result.text) != ""


silence_hallucination = detect_silence_hallucination


class BenchmarkCase(BaseModel):
    """One benchmark input and its reference transcript."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    name: str = Field(min_length=1)
    audio_path: Path
    reference_text: str = ""
    language: str | None = None
    backend: Backend = Backend.LOCAL
    model: WhisperModel | None = None
    beam_size: int = Field(default=5, ge=1, le=10)
    vad_filter: bool = True
    word_timestamps: bool = False
    device: str = "cpu"

    @property
    def has_reference(self) -> bool:
        return normalize_text(self.reference_text) != ""


class BenchmarkResult(BaseModel):
    """Measured quality and performance for one benchmark case."""

    model_config = ConfigDict(extra="forbid")

    name: str
    status: str = "completed"
    error: str | None = None
    job_id: str | None = None
    language: str | None = None
    detected_language: str | None = None
    has_reference: bool = False
    reference_text: str = ""
    hypothesis_text: str = ""
    audio_duration_seconds: float = 0.0
    duration_seconds: float = 0.0
    wer: float | None = None
    cer: float | None = None
    inference_seconds: float = 0.0
    model_load_seconds: float = 0.0
    total_seconds: float = 0.0
    rtf: float | None = None
    rtf_inference: float | None = None
    rtf_end_to_end: float | None = None
    peak_memory_bytes: int | None = None
    peak_memory_mb: float | None = None
    timestamp_violations: list[str] = Field(default_factory=list)
    silence_hallucination: bool = False
    warnings: list[str] = Field(default_factory=list)
    segment_count: int = 0
    metrics: dict[str, Any] = Field(default_factory=dict)


class BenchmarkRunner:
    """Run benchmark cases through an injectable transcription function."""

    def __init__(
        self,
        transcribe_func: Callable[[TranscriptionRequest], TranscriptionResult] | None = None,
        settings: Any | None = None,
    ) -> None:
        self.transcribe_func = transcribe_func
        self.settings = settings

    def _settings(self):
        if self.settings is not None:
            return self.settings
        from .config import Settings

        return Settings.from_env()

    def _request(self, case: BenchmarkCase) -> TranscriptionRequest:
        from .schemas import Device

        try:
            device = Device(case.device)
        except ValueError:
            device = Device.CPU
        return TranscriptionRequest(
            input=case.audio_path,
            backend=case.backend,
            model=case.model,
            language=case.language,
            beam_size=case.beam_size,
            vad_filter=case.vad_filter,
            word_timestamps=case.word_timestamps,
            device=device,
        )

    def _transcribe(self, request: TranscriptionRequest) -> TranscriptionResult:
        if self.transcribe_func is not None:
            return self.transcribe_func(request)
        from .engine import transcribe as run_transcription

        return run_transcription(request, settings=self._settings())

    def run_case(
        self,
        case: BenchmarkCase | dict[str, Any] | Any,
        *,
        transcribe_func: Callable[[TranscriptionRequest], TranscriptionResult] | None = None,
    ) -> BenchmarkResult:
        if isinstance(case, dict):
            case = dict(case)
            if "audio" in case and "audio_path" not in case:
                case["audio_path"] = case.pop("audio")
            if "reference" in case and "reference_text" not in case:
                case["reference_text"] = case.pop("reference")
            case = BenchmarkCase.model_validate(case)
        elif not isinstance(case, BenchmarkCase):
            case = BenchmarkCase.model_validate(case)

        func = transcribe_func or self.transcribe_func or self._transcribe
        started = time.perf_counter()
        peak_before = peak_memory_bytes()
        try:
            request = self._request(case)
            result = func(request) if transcribe_func is not None or self.transcribe_func is not None else self._transcribe(request)
            # The above keeps a single call path; func is already bound when provided.
            wall_elapsed = time.perf_counter() - started
            peak_after = peak_memory_bytes()
            peak = None
            if peak_before is not None or peak_after is not None:
                candidates = [value for value in (peak_before, peak_after) if value is not None]
                peak = max(candidates) if candidates else None

            duration = float(result.duration_seconds)
            inference_seconds = float(result.timing.inference_seconds)
            total_seconds = float(result.timing.total_seconds)
            if total_seconds <= 0:
                total_seconds = wall_elapsed
            rtf_inference_value = real_time_factor(inference_seconds, duration) if duration > 0 else None
            rtf_end_to_end_value = real_time_factor(total_seconds, duration) if duration > 0 else None
            wer_value = word_error_rate(case.reference_text, result.text) if case.has_reference else None
            cer_value = character_error_rate(case.reference_text, result.text) if case.has_reference else None
            issues = timestamp_violations(result)
            hallucination = detect_silence_hallucination(case.reference_text, result) if case.has_reference else False
            benchmark_result = BenchmarkResult(
                name=case.name,
                status="completed",
                job_id=result.job_id,
                language=case.language,
                detected_language=result.detected_language,
                has_reference=case.has_reference,
                reference_text=case.reference_text,
                hypothesis_text=result.text,
                audio_duration_seconds=duration,
                duration_seconds=duration,
                wer=wer_value,
                cer=cer_value,
                inference_seconds=inference_seconds,
                model_load_seconds=float(result.timing.model_load_seconds),
                total_seconds=total_seconds,
                rtf=rtf_inference_value,
                rtf_inference=rtf_inference_value,
                rtf_end_to_end=rtf_end_to_end_value,
                peak_memory_bytes=peak,
                peak_memory_mb=(peak / (1024 * 1024)) if peak is not None else None,
                timestamp_violations=issues,
                silence_hallucination=hallucination,
                warnings=list(result.warnings),
                segment_count=len(result.segments),
            )
            benchmark_result.metrics = {
                "wer": benchmark_result.wer,
                "cer": benchmark_result.cer,
                "rtf_inference": benchmark_result.rtf_inference,
                "rtf_end_to_end": benchmark_result.rtf_end_to_end,
                "inference_seconds": benchmark_result.inference_seconds,
                "total_seconds": benchmark_result.total_seconds,
                "peak_memory_bytes": benchmark_result.peak_memory_bytes,
            }
            return benchmark_result
        except Exception as exc:
            return BenchmarkResult(
                name=case.name,
                status="failed",
                error=str(exc),
                language=case.language,
                reference_text=case.reference_text,
                has_reference=case.has_reference,
            )

    def run(
        self,
        cases: Iterable[BenchmarkCase | dict[str, Any] | Any],
        *,
        transcribe_func: Callable[[TranscriptionRequest], TranscriptionResult] | None = None,
    ) -> list[BenchmarkResult]:
        func = transcribe_func or self.transcribe_func
        results: list[BenchmarkResult] = []
        for case in cases:
            results.append(self.run_case(case, transcribe_func=func))
        return results


BenchmarkSuite = BenchmarkRunner


def run_benchmark_case(
    case: Any,
    transcribe_func: Callable[[TranscriptionRequest], TranscriptionResult] | None = None,
    settings: Any | None = None,
) -> BenchmarkResult:
    return BenchmarkRunner(transcribe_func=transcribe_func, settings=settings).run_case(case, transcribe_func=transcribe_func)


def run_benchmark_suite(
    cases: Iterable[Any],
    transcribe_func: Callable[[TranscriptionRequest], TranscriptionResult] | None = None,
    settings: Any | None = None,
) -> list[BenchmarkResult]:
    return BenchmarkRunner(transcribe_func=transcribe_func, settings=settings).run(cases, transcribe_func=transcribe_func)


run_benchmarks = run_benchmark_suite


def summarize_benchmarks(results: Iterable[BenchmarkResult]) -> dict[str, Any]:
    items = list(results)
    if not items:
        return {"count": 0}
    def mean(values: list[float]) -> float | None:
        valid = [value for value in values if value is not None]
        return (sum(valid) / len(valid)) if valid else None

    return {
        "count": len(items),
        "completed": sum(1 for item in items if item.status == "completed"),
        "failed": sum(1 for item in items if item.status != "completed"),
        "mean_wer": mean([item.wer for item in items if item.wer is not None]),
        "mean_cer": mean([item.cer for item in items if item.cer is not None]),
        "mean_rtf_inference": mean([item.rtf_inference for item in items if item.rtf_inference is not None]),
        "mean_rtf_end_to_end": mean([item.rtf_end_to_end for item in items if item.rtf_end_to_end is not None]),
        "mean_peak_memory_mb": mean([item.peak_memory_mb for item in items if item.peak_memory_mb is not None]),
    }


def write_benchmark_report(
    path: str | Path,
    results: Iterable[BenchmarkResult],
    *,
    format: str | None = None,
) -> Path:
    destination = Path(path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    items = [result.model_dump(mode="json") for result in results]
    resolved_format = format or destination.suffix.lstrip(".").lower()
    if resolved_format == "csv":
        fieldnames = [
            "name",
            "status",
            "language",
            "detected_language",
            "audio_duration_seconds",
            "wer",
            "cer",
            "inference_seconds",
            "total_seconds",
            "rtf_inference",
            "rtf_end_to_end",
            "peak_memory_mb",
            "segment_count",
            "error",
        ]
        with destination.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for item in items:
                writer.writerow(item)
        return destination
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(items, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    return destination
