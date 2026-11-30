# VoiceDetectHub — Development Plan

Status: proposed | Baseline: 2026-11-30 | Execution tracker: ROADMAP.md

## 1. Objective
Build an independent Python ASR library that transcribes local audio/video files using Whisper models on Kaggle GPUs through `kaggle-gpu-connector`, with a local backend and a stable Python API. Reuse VoiceGenHub conventions without copying TTS-specific logic. MVP is CLI-first, batch-oriented, not real-time.

## 2. Reference repositories and evidence
- https://github.com/leweex95/voicegenhub — inspected master tree at `41422fd7a6e5208b2e218e9ba89439b8b9f6443c`; see `docs/kaggle_gpu.md`, `src/voicegenhub/runners/qwen_kaggle.py`, `providers/qwen.py`, `pyproject.toml`.
- https://github.com/leweex95/kaggle-gpu-connector — inspected README, jobs.py and downloader.py. Dataset synchronization is documented; actual private dataset attachment, readiness, deletion and run-specific retrieval require verification. VoiceGenHub pins connector revision `db07d9f`; do not assume master and pinned APIs match.
- https://github.com/SYSTRAN/faster-whisper — proposed inference engine; verify runtime compatibility before pinning.

No implementation or live Kaggle test has been performed. All requirements below are proposed decisions, not observed capabilities.

## 3. Scope
### MVP
- Windows-friendly CLI and importable Python package; Linux CI and Kaggle runner.
- Local CPU inference and remote Kaggle GPU inference; optional local CUDA.
- Common decodable WAV, MP3, FLAC, M4A, OGG and MP4 audio streams; explicit errors for unsupported/encrypted/corrupt files.
- Configurable multilingual Whisper model, automatic or explicit language, segment timestamps, VAD configurable.
- JSON canonical result, TXT/SRT/VTT local exporters.
- Private input staging, validated output retrieval, bounded polling, cancellation, cleanup reporting.
- One input per job initially; no notebook source embedding of audio.
### Subsequent release
Batch manifests, resumable jobs, word timestamps, benchmarks, optional translation to English. Speaker diarization, HTTP API and other ASR engines only after core reliability. No speaker identification, live streaming, web UI, summarization or training in MVP.

## 4. Architecture
```mermaid
flowchart TD
  A[CLI / Python API] --> B[Validate request and media]
  B --> C{Backend}
  C -->|local| D[faster-whisper]
  C -->|Kaggle| E[Connector private input staging]
  E --> F[Connector deploy and monitor]
  F --> G[Kaggle ASR runner]
  G --> H[Connector retrieve result]
  D --> I[Validate canonical result]
  H --> I
  I --> J[JSON / TXT / SRT / VTT]
```
Model/provider and execution backend are separate dimensions. Connector owns generic remote transport, scheduling, cancellation and artifact retrieval; VoiceDetectHub owns media validation, ASR options, inference, transcript validation and exporters. Keep dependencies one-directional. No VoiceGenHub runtime dependency. Use small explicit interfaces, not speculative plugin discovery frameworks.

Proposed layout:
```text
src/voicedetecthub/
  __init__.py
  __main__.py
  cli.py
  config.py
  schemas.py
  engine.py
  errors.py
  audio.py
  providers/base.py
  providers/whisper.py
  backends/local.py
  backends/kaggle.py
  runners/whisper_kaggle.py
  exporters.py
  jobs.py
 tests/{unit,integration,live,fixtures}/
 .github/workflows/
 pyproject.toml
 README.md
 AGENTS.md
 DEVELOPMENT_PLAN.md
 ROADMAP.md
```
Use Poetry, Click, Pydantic, pytest and structured logging consistent with VoiceGenHub. Keep remote client install lightweight: `[kaggle]` connector dependencies, `[local]` inference dependencies. Verify supported Python versions before declaring them. Pin remote runtime and connector revision; document CUDA/cuDNN/CTranslate2 compatibility. Do not silently downgrade to CPU on remote GPU failure.

## 5. Contracts
`TranscriptionRequest`: input path, backend, model, language (null=auto), task (transcribe initially), beam size, VAD flag, optional word timestamps (capability-gated), output options. Validate model allowlist and numeric ranges. Reject incompatible options before upload.

`TranscriptionResult` schema v1: job_id, schema_version, source identifier/hash, model and runtime versions, backend, detected language and optional probability, duration_seconds, segments, text, warnings, timing metadata. Segment: id, start_seconds, end_seconds, text, optional words (text/start/end/probability). Preserve Unicode; finite nonnegative times, monotonic starts, end >= start, bounded by duration with documented tolerance. Allow empty segments for silence. Do not treat confidence as calibrated accuracy. No fabricated timestamps or inferred speaker names.

`JobManifest`: job_id, request fingerprint, input SHA-256, staged dataset reference/version, kernel/run identifier if available, attempt number, state, timestamps, expected artifacts, cleanup status, sanitized error. Store locally atomically; exclude secrets and transcript contents. Version contracts and reject unknown incompatible major versions.

Proposed API: `transcribe(request) -> TranscriptionResult`; later `submit`, `status`, `resume`, `cancel`. CLI examples:
```bash
voicedetecthub transcribe recording.mp3 --backend kaggle --model large-v3 --format json --output transcript.json
voicedetecthub transcribe sample.wav --backend local --model small --language hu
voicedetecthub transcribe interview.m4a --backend kaggle --format srt
```
Default local backend to prevent unexpected uploads; explicit Kaggle selection. Proposed remote default large-v3, local small, GPU float16 on verified T4, CPU int8. Benchmark before finalizing. Use one GPU initially; dual T4 allocation does not imply automatic two-GPU acceleration.

## 6. Media and transfer design
Validate file existence, readable audio stream, duration and configurable size limits. Use PyAV/faster-whisper decoding or FFmpeg where conversion is necessary; avoid mandatory conversion of every file. For video extract audio only; do not upload unnecessary video. Preserve original timeline; no destructive silence trimming. Use temporary paths and argument arrays, not shell interpolation. Long recordings use native Whisper windowing initially; explicit chunking only when justified, with overlap reconciliation and absolute timestamps.

Stage audio in a private, uniquely named per-job dataset via connector, with immutable input hash and manifest. Verify ownership, visibility, upload readiness and exact attachment before launching. Never fall back to public datasets. Avoid shared mutable datasets and notebook collisions. If Kaggle cannot provide safe attachment or cleanup, block the remote release; evaluate alternate authorized private transport separately. Keep raw media out of notebook source, logs, git, CI artifacts and output directories. Credentials stay local; no embedded API keys. Require explicit remote-processing choice; document platform retention and deletion limitations. Do not promise guaranteed erasure.

## 7. Runner and orchestration
Runner receives small validated request metadata and reads staged media from the mounted input path. Install pinned dependencies, verify GPU and compatible runtime, load model once, iterate segments, write canonical JSON atomically to working output, write completion manifest last. Include job ID, input hash, result hash and schema version. Do not emit transcript text in logs. Runner errors must fail execution rather than generate fake success.

Lifecycle: VALIDATED → STAGING → QUEUED → RUNNING → RETRIEVING → SUCCEEDED; terminal FAILED/CANCELLED; cancellation requested is nonterminal; unknown remote status is not success. Cleanup status independent of inference success. Distinguish upload, queue, execution and download deadlines. Retry only transient failures with bounded backoff; do not retry invalid media, incompatible runtime or quota exhaustion blindly. Reconcile ambiguous submission before retry. Never cancel another job or overwrite a busy notebook. Account-level concurrency must coexist with VoiceGenHub. Use unique run correlation or isolated kernel IDs; validate output manifest against current job to reject stale results. Resume must not redeploy a running job. Download JSON and manifest into fresh temp directory; validate hashes before publishing local outputs. No success based solely on file count. Generate subtitle/text exports locally. Keep diagnostic logs sanitized; do not treat TXT transcript as diagnostic log.

## 8. Verification and acceptance
- Unit: schemas, config precedence, CLI validation, Unicode, timestamp formatting, silent audio, path handling, export golden fixtures, state transitions and cleanup errors.
- Mock connector: dataset privacy/readiness, timeout, queue retry, cancellation, stale output, missing manifest, duplicate submission, concurrent clients, unknown status, download corruption and credential redaction.
- Local integration: licensed/synthetic short English and Hungarian clips, silence, corrupt file, video extraction, model load; optional slow tests.
- Live Kaggle: explicitly authorized run; private input visibility and attachment; actual GPU runtime; short clip then >=60-minute authorized fixture; download and cleanup; cancellation and resume before reliability release. Record model, accelerator, versions, job ID (sanitized), timing and outcome. Never claim live success from mocks.
- Quality: reference transcripts in EN/HU/DE; report WER (CER where useful), timestamp checks, silence hallucinations; establish baseline before setting numerical quality thresholds. Report inference RTF = inference seconds/audio seconds, end-to-end RTF, queue/upload/model load/download time separately, peak GPU memory where available. No unsupported speed claims.
- CI: lint, unit tests, mocked integration, build/install smoke on Windows/Linux. Live jobs opt-in only, secrets protected, no untrusted PR execution with credentials. Connector changes require regression coverage for VoiceGenHub's existing pinned integration.

## 9. Release gates
- POC: verified private transport and actual GPU short transcription.
- MVP: local and Kaggle CLI/API, canonical outputs, >=60-minute test, privacy and failure gates, documentation and reproducible installation.
- Reliable release: batch/resume/cancel, concurrent-job isolation, recovery tests, measured quality/performance.
- Advanced release: only independently justified features with acceptance tests.

## 10. Risks and open decisions
Kaggle quota/availability/terms and session limits; dataset retention/deletion; pinned connector API divergence; GPU library compatibility; stale notebook outputs; multilingual accuracy and code switching; long-file memory/disk use. Verify all in roadmap tasks. No guaranteed free GPU capacity or unlimited input size. Initial model, backend defaults, transport and package layout are proposed, not user-approved immutable decisions. Do not change external repositories or publish packages without authorization.
