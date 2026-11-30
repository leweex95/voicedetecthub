# VoiceDetectHub — Execution Roadmap

Last updated: 2026-11-30 | Baseline: planning only | Active milestone: M0 | Next: VDH-001

## Tracking protocol
Execute dependency-ready tasks in priority order (P0 critical, P1 reliability, P2 optional). Within priority use task ID order unless a documented dependency requires otherwise. Status: TODO, IN_PROGRESS, BLOCKED, PAUSED, VERIFY, DONE, DEFERRED. DONE requires acceptance evidence; VERIFY means implementation exists but acceptance is incomplete. Keep at most one active task per agent; coordinate ownership. Update this file at start, stop and completion of each task. Do not mark planned work complete. External live verification is separate from local tests.

## Task register
| ID | Priority | Milestone | Task | Depends on | Acceptance evidence | Status |
|---|---|---|---|---|---|---|
| VDH-001 | P0 | M0 | Audit connector pinned vs master APIs and VoiceGenHub reuse | — | API matrix with exact revisions and gaps | TODO |
| VDH-002 | P0 | M0 | Verify private dataset creation, readiness, attachment, deletion and retention constraints | 001 | Authorized synthetic transfer evidence; no public fallback | TODO |
| VDH-003 | P0 | M0 | Define connector change contract and backward compatibility | 001,002 | Documented transport, run identity, cancellation and artifact interfaces | TODO |
| VDH-004 | P0 | M1 | Scaffold package, CLI, optional extras, CI, docs | 001 | Clean install and CLI help on Windows/Linux | TODO |
| VDH-005 | P0 | M1 | Implement request/result/job schemas and error taxonomy | 004 | Schema and validation tests | TODO |
| VDH-006 | P0 | M1 | Implement media probing, validation and audio extraction | 005 | Supported formats, corrupt media and path tests | TODO |
| VDH-007 | P0 | M1 | Implement local faster-whisper adapter | 005,006 | Short local transcript and silence test | TODO |
| VDH-008 | P0 | M1 | Implement canonical JSON and TXT/SRT/VTT exporters | 005 | Unicode and timestamp golden tests | TODO |
| VDH-009 | P0 | M2 | Implement/verify generic private staging in connector | 003 | Private immutable input, readiness and cleanup tests | TODO |
| VDH-010 | P0 | M2 | Implement/verify connector run correlation, bounded polling, cancellation, artifact retrieval | 003 | Stale outputs rejected, timeout and cancel tests, VoiceGenHub regression | TODO |
| VDH-011 | P0 | M2 | Implement Kaggle backend adapter and manifest persistence | 005,006,009,010 | Mocked full lifecycle and failure tests | TODO |
| VDH-012 | P0 | M2 | Implement pinned Kaggle Whisper runner | 007,011 | GPU preflight, valid result and completion manifest tests | TODO |
| VDH-013 | P0 | M2 | Live short-file GPU POC | 012 | Actual GPU inference, verified private input and downloaded output | TODO |
| VDH-014 | P0 | M3 | Integrate public CLI/API and backend selection | 007,008,011,012 | End-to-end local and mocked remote tests | TODO |
| VDH-015 | P0 | M3 | Validate long audio and resource limits | 013,014 | Authorized >=60-minute GPU recording, timing and complete result | TODO |
| VDH-016 | P0 | M3 | Privacy, cleanup and failure release gate | 013,014 | No secret/media leakage; cleanup status and failure tests | TODO |
| VDH-017 | P0 | M3 | MVP packaging, docs and release review | 015,016 | CI green, reproducible install, all P0 gates evidenced | TODO |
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
| RISK-001 | 002,009 | OPEN RISK | Private dataset lifecycle not verified | Demonstrate safe staging/attachment and document retention | Unassigned | Audit connector and request authorized smoke test |
| RISK-002 | 010 | OPEN RISK | Existing downloader uses file-count stability and image defaults | Verify run-specific artifact integrity | Unassigned | Inspect pinned connector APIs |
| RISK-003 | 012,013 | OPEN RISK | Kaggle CUDA/runtime/quota unknown | Successful authorized GPU run | Unassigned | Pin compatible dependencies |

No confirmed execution blockers or temporary halts yet. Risks are not proof of failure. For BLOCKED record exact error, evidence, dependency, owner and unblock condition. For PAUSED record reason, safe checkpoint, resume trigger and next command. Never spin on an external dependency; switch to next independent task.

## Current handover
- Completed: repository inspection and proposed planning only; no code or tests.
- Active implementation: none.
- Last verified commit: none for VoiceDetectHub.
- Next action: VDH-001; inspect exact connector revisions and document APIs.
- External requirements: authorized Kaggle account/credentials, quota, permission for live tests and connector changes.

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

## Decision log
| ID | Decision | Status | Rationale |
|---|---|---|---|
| D-001 | Independent ASR package; shared connector | Proposed | Avoid TTS coupling and duplicate orchestration |
| D-002 | Private datasets for audio, no source embedding | Proposed, verify M0 | Large input transport and privacy |
| D-003 | faster-whisper; local small / remote large-v3 | Proposed | Efficient inference; benchmark before final defaults |
| D-004 | Canonical JSON, local exporters | Proposed | Stable API and smaller remote artifact surface |
| D-005 | CLI-first, explicit remote opt-in | Proposed | Minimal scope and privacy |
