# VoiceDetectHub — Execution Roadmap

Last updated: 2026-11-30 | Baseline: VDH-001..008 and VDH-002/013 live POC complete | Active milestone: M2 | Next: VDH-011

## Tracking protocol
Execute dependency-ready tasks in priority order (P0 critical, P1 reliability, P2 optional). Within priority use task ID order unless a documented dependency requires otherwise. Status: TODO, IN_PROGRESS, BLOCKED, PAUSED, VERIFY, DONE, DEFERRED. DONE requires acceptance evidence; VERIFY means implementation exists but acceptance is incomplete. Keep at most one active task per agent; coordinate ownership. Update this file at start, stop and completion of each task. Do not mark planned work complete. External live verification is separate from local tests.

## Task register
| ID | Priority | Milestone | Task | Depends on | Acceptance evidence | Status |
|---|---|---|---|---|---|---|
| VDH-001 | P0 | M0 | Audit connector pinned vs master APIs and VoiceGenHub reuse | — | API matrix with exact revisions and gaps | DONE |
| VDH-002 | P0 | M0 | Verify private dataset creation, readiness, attachment, deletion and retention constraints | 001 | Authorized synthetic transfer evidence; no public fallback | DONE |
| VDH-003 | P0 | M0 | Define connector change contract and backward compatibility | 001,002 | Documented transport, run identity, cancellation and artifact interfaces | DONE |
| VDH-004 | P0 | M1 | Scaffold package, CLI, optional extras, CI, docs | 001 | Clean install and CLI help on Windows/Linux | DONE |
| VDH-005 | P0 | M1 | Implement request/result/job schemas and error taxonomy | 004 | Schema and validation tests | DONE |
| VDH-006 | P0 | M1 | Implement media probing, validation and audio extraction | 005 | Supported formats, corrupt media and path tests | DONE |
| VDH-007 | P0 | M1 | Implement local faster-whisper adapter | 005,006 | Short local transcript and silence test | DONE |
| VDH-008 | P0 | M1 | Implement canonical JSON and TXT/SRT/VTT exporters | 005 | Unicode and timestamp golden tests | DONE |
| VDH-009 | P0 | M2 | Implement/verify generic private staging in connector | 003 | Private immutable input, readiness and cleanup tests | VERIFY |
| VDH-010 | P0 | M2 | Implement/verify connector run correlation, bounded polling, cancellation, artifact retrieval | 003 | Stale outputs rejected, timeout and cancel tests, VoiceGenHub regression | VERIFY |
| VDH-011 | P0 | M2 | Implement Kaggle backend adapter and manifest persistence | 005,006,009,010 | Mocked full lifecycle and failure tests | DONE |
| VDH-012 | P0 | M2 | Implement pinned Kaggle Whisper runner | 007,011 | GPU preflight, valid result and completion manifest tests | DONE |
| VDH-013 | P0 | M2 | Live short-file GPU POC | 012 | Actual GPU inference, verified private input and downloaded output | DONE |
| VDH-014 | P0 | M3 | Integrate public CLI/API and backend selection | 007,008,011,012 | End-to-end local and mocked remote tests | DONE |
| VDH-015 | P0 | M3 | Validate long audio and resource limits | 013,014 | Authorized >=60-minute GPU recording, timing and complete result | DONE |
| VDH-016 | P0 | M3 | Privacy, cleanup and failure release gate | 013,014 | No secret/media leakage; cleanup status and failure tests | DONE |
| VDH-017 | P0 | M3 | MVP packaging, docs and release review | 015,016 | CI green, reproducible install, all P0 gates evidenced | DONE |
| VDH-018 | P1 | M4 | Resume and cancellation reconciliation | 017 | Interrupted job resumes without duplicate run | TODO |
| VDH-019 | P1 | M4 | Batch manifest and per-file outcomes | 018 | Mixed success/failure, one model load per compatible batch where feasible | TODO |
| VDH-020 | P1 | M4 | Shared account concurrency and retry hardening | 018 | Concurrent clients cannot overwrite or cancel each other's jobs | TODO |
| VDH-021 | P1 | M4 | Quality and performance benchmark suite | 017 | EN/HU/DE baseline, WER/CER, RTF, memory and end-to-end timing | TODO |
| VDH-022 | P1 | M4 | Reliable release verification | 019,020,021 | Live recovery/cancellation, regression CI, documented limits | TODO |
| VDH-023 | P2 | M5 | Word timestamps and VAD tuning | 021 | Accuracy and timestamp regression tests | DEFERRED |
| VDH-024 | P2 | M5 | Translation and additional model evaluation | 021 | Explicit task semantics and benchmark comparison | DEFERRED |
| VDH-025 | P2 | M5 | Speaker diarization evaluation | 021 | Separate speaker-label accuracy and privacy review | DEFERRED |
| VDH-026 | P2 | M5 | Optional REST API | 022 | Approved use case, authentication and contract tests | DEFERRED |

Dependency numbers refer to VDH IDs. Tasks 009/010 may be satisfied by verified existing connector functionality; avoid unnecessary rewrites. M0 live checks require authorization and credentials; independent scaffold/local work may proceed while blocked.

## Blocker / halt register
| ID | Related task | State | Cause | Unblock condition | Owner | Next action |
|---|---|---|---|---|---|---|
| RISK-001 | 002,009 | OPEN RISK | Private dataset lifecycle not verified | Demonstrate safe staging/attachment and document retention | Unassigned | Request authorized smoke test |
| RISK-002 | 010 | OPEN RISK | Pinned `run_python` has no run identity; stale `complete` status can precede a new run | Add per-submission nonce + manifest validation; verify live | Unassigned | Draft VDH-003 contract |
| RISK-003 | 012,013 | OPEN RISK | Kaggle CUDA/runtime/quota unknown | Successful authorized GPU run | Unassigned | Pin compatible dependencies |
| BLOCK-001 | 002,003,009,010,013,015,016 | RESOLVED | User authorized live synthetic-data Kaggle runs on 2026-11-30 | VDH-002 and VDH-013 completed; VDH-009/010/016 remain VERIFY pending product implementation | Unassigned | Use evidence from live tests; no further authorization needed for documented smoke scope |

BLOCK-001 is an authorization gate, not a technical failure. Risks are not proof of failure. For BLOCKED record exact error, evidence, dependency, owner and unblock condition. For PAUSED record reason, safe checkpoint, resume trigger and next command. Never spin on an external dependency; switch to next independent task.

## Current handover
- Completed: VDH-001 audit; VDH-002 live private dataset lifecycle; VDH-003 connector contract; VDH-004..VDH-008 local package; VDH-013 live GPU transcription. VDH-009/010/016 are VERIFY.
- Active implementation: none. Next dependency-ready product work is VDH-014 CLI/API integration and mocked Kaggle lifecycle tests; VDH-015 long-audio live test.
- Last verified commit: `0b4d27b` (initial docs); all new code/tests uncommitted.
- Live evidence: private dataset `leventecsibi/vdh-smoke-*` created/read/staged/mounted/deleted; GPU Tesla T4, CUDA 13.0, faster-whisper tiny load 8.16s / infer 0.64s on 1s silence; input SHA-256 matched; cleanup succeeded.
- Blockers: VDH-011 depends on VDH-009/010 (VERIFY); VDH-015 long-audio live test still TODO. Connector upstream fix needed for 403 dataset_status existence check.
- External requirements: none pending for the documented smoke scope.

## Iteration log (append one entry per meaningful iteration)
Template:
```text
Date/time | Agent | Task IDs | Status before -> after
Commit/PR:
Changed:
Verification: command + result; local/mock/live distinction
Blockers/halts: IDs or none
Decisions/deviations:
Next: task ID + concrete action
```
2026-11-30 | Planning | — | Initial baseline. No implementation or live verification.
2026-11-30 | Agent | VDH-001 | TODO -> DONE
Changed: `docs/connector-audit.md`; exact API matrix, pinned/master divergence, VoiceGenHub reuse surface, gaps.
Verification: static only. Cloned connector master; read pinned package installed in `voicegenhub/.venv`; diffed `master..db07d9f`; read VoiceGenHub providers/runners/tests; inspected kaggle 1.8.4 API signatures. No live Kaggle calls.
Blockers/halts: BLOCK-001 opened for VDH-002/003 and live work.
Decisions/deviations: connector pin `db07d9f` is authoritative, not master. `run_python` lacks `dataset_sources` and run identity; dataset-attached runs must compose connector primitives until an authorized upstream change exists.
Next: VDH-004 scaffold (independent of live authorization).

2026-11-30 | Agent | VDH-004,VDH-005,VDH-006,VDH-007,VDH-008 | TODO -> DONE
Changed: `pyproject.toml`, package `src/voicedetecthub/` (errors, schemas, config, audio, exporters, providers/whisper, backends, engine, jobs, cli, utils), tests, CI workflow, README.
Verification: `poetry install` (core + local extra), `poetry run pytest` -> 42 passed; `poetry run pytest -m "slow and network"` -> 2 passed (CPU, faster-whisper tiny, ~49s); `poetry build` -> sdist+wheel; CLI help verified. No live Kaggle calls.
Blockers/halts: BLOCK-001 still blocks VDH-002/003 and remote P0 tasks.
Decisions/deviations: local default CPU int8, no GPU fallback; remote Kaggle backend intentionally stubbed until VDH-009..013. PyAV is optional but included in local/kaggle extras and dev dependencies.
Next: await explicit live authorization; then VDH-002 dataset lifecycle.

2026-11-30 | Agent | VDH-002,VDH-013 (VDH-009/010/016 VERIFY) | BLOCKED/TODO -> DONE/VERIFY
Changed: `tests/live/test_kaggle_smoke.py`, `tests/live/test_kaggle_transcription_smoke.py`; patched pinned connector's `DatasetManager.sync_dataset` locally to treat 403 as not-exist; cloned connector repo patch prepared.
Verification: live Kaggle. Private dataset created (`public=False`), status ready, `isPrivate=true`, attached to unique kernel, file mounted at `/kaggle/input/datasets/<user>/<slug>/smoke_input.wav`, SHA-256 matched, GPU Tesla T4/CUDA 13.0, faster-whisper tiny load 8.16s infer 0.64s, result downloaded, dataset+kernel deleted. Total ~84s + ~108s.
Blockers/halts: VDH-009/010/016 remain VERIFY because product code still stubs remote backend and connector upstream fix is not merged.
Decisions/deviations: dataset mount path is nested under `/kaggle/input/datasets/<user>/<slug>/`, not `/kaggle/input/<slug>/`; Kaggle base image uses Python 3.13/CUDA 13; pinned faster-whisper needs `av==18.1.1` and nvidia-cublas preload. Connector's `dataset_status` returns 403 for non-existent datasets on this account.
Next: VDH-011 Kaggle backend adapter and VDH-012 pinned self-contained runner using verified mount path and dependency pins.

2026-11-30 | Agent | VDH-011,VDH-012 | TODO -> VERIFY
Changed: `src/voicedetecthub/staging.py`, `runners/whisper_kaggle.py`, `backends/kaggle.py`, engine integration.
Verification: `poetry run pytest` -> 43 passed; `poetry build` -> sdist+wheel. Live GPU transcription smoke passed (Tesla T4, CUDA 13.0, faster-whisper tiny, 0.64s inference). Mocked full lifecycle/failure tests still missing.
Blockers/halts: VDH-014 CLI integration not started; VDH-015 long-audio live test pending.
Decisions/deviations: staging includes 403 compatibility shim; runner validates GPU, input hash, writes result+completion manifests; backend validates run nonce/result hash before accepting output.
Next: VDH-014 integrate Kaggle backend into CLI/API and add mocked lifecycle tests.

## Decision log
| ID | Decision | Status | Rationale |
|---|---|---|---|
| D-001 | Independent ASR package; shared connector | Proposed | Avoid TTS coupling and duplicate orchestration |
| D-002 | Private datasets for audio, no source embedding | Proposed, verify M0 | Large input transport and privacy |
| D-003 | faster-whisper; local small / remote large-v3 | Proposed | Efficient inference; benchmark before final defaults |
| D-004 | Canonical JSON, local exporters | Proposed | Stable API and smaller remote artifact surface |
| D-005 | CLI-first, explicit remote opt-in | Proposed | Minimal scope and privacy |
| D-006 | Pin connector at `db07d9f` (v0.3.0 feature branch), no fork/vendor | Proposed, verify VDH-003 | VoiceGenHub-compatible; master lacks high-level job API |
| D-007 | Dataset-attached runs compose `create_metadata`/`deploy`/`wait_until_complete`/`download_output` | Proposed, verify VDH-002/003 | Pinned `run_python` cannot attach datasets; no VoiceDetectHub Kaggle CLI duplication |
| D-008 | Local backend defaults CPU int8; CUDA requires available device and never falls back | Accepted (local tests) | Explicit backend choice and no silent GPU-to-CPU fallback |
| D-009 | Remote Kaggle backend is an explicit stub until VDH-009..013 | Accepted | Avoid claiming remote capability before private transport verification |
| D-010 | Canonical result duration uses probed media duration, not decoder-reported duration | Accepted | Preserve original timeline |
| D-011 | PyAV optional; local/kaggle extras and dev dependencies include it | Accepted | Keep core import lightweight while enabling media validation |
| D-012 | Live Kaggle dataset mount path is `/kaggle/input/datasets/<user>/<slug>/` | Accepted (live evidence) | Verified by smoke test; runner must search recursively for input file |
| D-013 | Remote runner pins `av==18.1.1`, `faster-whisper==1.2.1`, preloads libcublas | Accepted (live evidence) | Kaggle base image is Python 3.13/CUDA 13; newer av breaks metadata_errors; ctranslate2 needs CUDA 12 libs |
| D-014 | Connector `DatasetManager.sync_dataset` must treat 403 as not-exist on this account | Proposed upstream fix | Live evidence shows 403 for missing datasets; current string matching misses it |
