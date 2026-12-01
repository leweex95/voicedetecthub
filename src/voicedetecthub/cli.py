"""Command-line interface for VoiceDetectHub."""

from __future__ import annotations

import sys
from pathlib import Path

import click

from .config import Settings
from .engine import transcribe as run_transcription
from .engine import transcribe_batch as run_batch
from .errors import VoiceDetectHubError
from .exporters import export
from .schemas import Backend, OutputFormat, TranscriptionRequest, WhisperModel
from .utils.logger import configure_from_env, get_logger

logger = get_logger(__name__)


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.option("--verbose", "-v", count=True, help="Increase logging verbosity.")
@click.version_option(package_name="voicedetecthub")
def cli(verbose: int) -> None:
    configure_from_env()
    if verbose:
        from .utils.logger import configure_logging

        configure_logging("DEBUG")


@cli.command("transcribe")
@click.argument("input_path", type=click.Path(exists=True, dir_okay=False, readable=True, path_type=Path))
@click.option("--backend", type=click.Choice([b.value for b in Backend]), default=None, help="Execution backend.")
@click.option("--model", type=click.Choice([m.value for m in WhisperModel]), default=None, help="Whisper model.")
@click.option("--language", default=None, help="ISO language code or 'auto'.")
@click.option("--beam-size", type=click.IntRange(1, 10), default=None, help="Beam size (1-10).")
@click.option("--vad/--no-vad", default=None, help="Enable VAD filtering.")
@click.option("--word-timestamps/--no-word-timestamps", default=None, help="Enable word timestamps (local only).")
@click.option("--device", type=click.Choice(["cpu", "cuda"]), default=None, help="Local device.")
@click.option("--format", "output_format", type=click.Choice([f.value for f in OutputFormat]), default="json", show_default=True)
@click.option("--output", "-o", type=click.Path(dir_okay=False, writable=True, path_type=Path), default=None, help="Output file path.")
@click.option("--jobs-dir", type=click.Path(file_okay=False, path_type=Path), default=None, help="Job manifest directory.")
def transcribe_command(
    input_path: Path,
    backend: str | None,
    model: str | None,
    language: str | None,
    beam_size: int | None,
    vad: bool | None,
    word_timestamps: bool | None,
    device: str | None,
    output_format: str,
    output: Path | None,
    jobs_dir: Path | None,
) -> None:
    """Transcribe a local audio/video file."""
    settings = Settings.from_env()
    overrides: dict[str, object] = {}
    if backend is not None:
        overrides["default_backend"] = Backend(backend)
    if device is not None:
        overrides["device"] = device
    if beam_size is not None:
        overrides["beam_size"] = beam_size
    if vad is not None:
        overrides["vad_filter"] = vad
    if word_timestamps is not None:
        overrides["word_timestamps"] = word_timestamps
    if jobs_dir is not None:
        overrides["jobs_dir"] = jobs_dir
    settings = settings.with_overrides(**overrides)

    try:
        request = TranscriptionRequest(
            input=input_path,
            backend=settings.default_backend if backend is None else Backend(backend),
            model=WhisperModel(model) if model is not None else None,
            language=language,
            beam_size=settings.beam_size if beam_size is None else beam_size,
            vad_filter=settings.vad_filter if vad is None else vad,
            word_timestamps=settings.word_timestamps if word_timestamps is None else word_timestamps,
            device=settings.device if device is None else device,
        )
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc

    try:
        result = run_transcription(request, settings=settings)
    except VoiceDetectHubError as exc:
        click.echo(str(exc), err=True)
        sys.exit(exc.exit_code)
    except Exception as exc:  # pragma: no cover - defensive
        click.echo(f"Unexpected error: {exc}", err=True)
        sys.exit(1)

    fmt = OutputFormat(output_format)
    content = export(result, fmt, output)
    if output is None:
        click.echo(content, nl=False)
    else:
        click.echo(f"Wrote {output}", err=True)


@cli.command("benchmark")
@click.option("--manifest", "manifest_path", type=click.Path(exists=True, dir_okay=False, readable=True, path_type=Path), required=True, help="JSON list of benchmark cases.")
@click.option("--output", "-o", type=click.Path(dir_okay=False, writable=True, path_type=Path), default=None, help="Write the benchmark report to this path.")
@click.option("--format", "report_format", type=click.Choice(["json", "csv"]), default="json", show_default=True, help="Report format.")
def benchmark_command(manifest_path: Path, output: Path | None, report_format: str) -> None:
    """Run a quality and performance benchmark suite."""
    import json

    from .benchmarks import BenchmarkCase, run_benchmark_suite, summarize_benchmarks, write_benchmark_report

    try:
        raw_cases = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise click.ClickException(f"Invalid benchmark manifest: {exc}") from exc
    if not isinstance(raw_cases, list):
        raise click.ClickException("Benchmark manifest must be a JSON list.")

    cases = []
    for item in raw_cases:
        if not isinstance(item, dict):
            raise click.ClickException("Each benchmark case must be a JSON object.")
        normalized = dict(item)
        if "audio" in normalized and "audio_path" not in normalized:
            normalized["audio_path"] = normalized.pop("audio")
        cases.append(normalized)

    try:
        results = run_benchmark_suite(cases)
    except Exception as exc:  # pragma: no cover - defensive
        raise click.ClickException(str(exc)) from exc

    summary = summarize_benchmarks(results)
    if output is not None:
        destination = write_benchmark_report(output, results, format=report_format)
        click.echo(f"Wrote {destination}", err=True)
    else:
        click.echo(json.dumps([result.model_dump(mode="json") for result in results], ensure_ascii=False, indent=2))

    click.echo(
        "Benchmark summary: "
        f"{summary.get('completed', 0)}/{summary.get('count', 0)} completed, "
        f"mean WER={summary.get('mean_wer')}, mean RTF={summary.get('mean_rtf_inference')}",
        err=True,
    )


@cli.command("batch")
@click.argument("input_paths", nargs=-1, required=True, type=click.Path(exists=True, dir_okay=False, readable=True, path_type=Path))
@click.option("--backend", type=click.Choice([b.value for b in Backend]), default=None, help="Execution backend.")
@click.option("--model", type=click.Choice([m.value for m in WhisperModel]), default=None, help="Whisper model.")
@click.option("--language", default=None, help="ISO language code or 'auto'.")
@click.option("--output-dir", type=click.Path(file_okay=False, writable=True, path_type=Path), default=None, help="Directory for per-file JSON outputs.")
@click.option("--jobs-dir", type=click.Path(file_okay=False, path_type=Path), default=None, help="Job manifest directory.")
def batch_command(
    input_paths,
    backend,
    model,
    language,
    output_dir,
    jobs_dir,
) -> None:
    """Transcribe multiple local audio/video files."""
    settings = Settings.from_env()
    overrides = {}
    if backend is not None:
        overrides["default_backend"] = Backend(backend)
    if jobs_dir is not None:
        overrides["jobs_dir"] = jobs_dir
    settings = settings.with_overrides(**overrides)

    try:
        result = run_batch(
            list(input_paths),
            settings=settings,
            backend=Backend(backend) if backend is not None else None,
            model=WhisperModel(model) if model is not None else None,
            language=language,
        )
    except VoiceDetectHubError as exc:
        click.echo(str(exc), err=True)
        sys.exit(exc.exit_code)
    except Exception as exc:  # pragma: no cover - defensive
        click.echo(f"Unexpected error: {exc}", err=True)
        sys.exit(1)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        for outcome in result.outcomes:
            if outcome.result is not None:
                destination = output_dir / (Path(outcome.input).stem + ".json")
                destination.write_text(outcome.result.model_dump_json(indent=2), encoding="utf-8")
                click.echo(f"Wrote {destination}", err=True)

    click.echo(
        f"Batch {result.batch_id}: {result.succeeded} succeeded, {result.failed} failed",
        err=True,
    )

def main() -> None:
    try:
        cli()
    except VoiceDetectHubError as exc:
        click.echo(str(exc), err=True)
        sys.exit(exc.exit_code)


if __name__ == "__main__":
    main()


