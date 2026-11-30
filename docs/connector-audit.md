# Kaggle connector audit (VDH-001)

Status: complete for static/code audit; live lifecycle checks are VDH-002.
Audit date: 2026-11-30.

## Revisions inspected

| Artifact | Revision / version | Evidence |
|---|---|---|
| `kaggle-gpu-connector` master | `55c0c99` (v0.2.1) | cloned `github.com/leweex95/kaggle-gpu-connector`, `git log` |
| `kaggle-gpu-connector` pinned by VoiceGenHub | `db07d9f` (v0.3.0) | `voicegenhub/pyproject.toml` lines 26, 47; `direct_url.json` in `.venv` confirms `db07d9fd570aaa121f62cee1a7a767a887e44537` |
| `kaggle` client | 1.8.4 | `voicegenhub/.venv` |
| VoiceGenHub | `41422fd` (v1.2.0) | local clone |
| Connector branch | `origin/feature/high-level-job-runner` at `db07d9f`, ahead of master | `git log --all` |

Important: the pinned revision is **not on master**. It is a feature branch three commits ahead of v0.2.1. Code in the pinned wheel must be treated as the contract, not master.

## API matrix

Legend: `—` absent; otherwise signature/behaviour.

### `kaggle_connector.jobs`

| API | master `55c0c99` | pinned `db07d9f` | Reuse in VoiceDetectHub |
|---|---|---|---|
| `JobManager(kernel_id=None)` | yes | yes | yes |
| `get_status(kernel_id=None) -> str` | yes; regex on CLI text, `"unknown"` on error | yes | yes; unknown is not success |
| `select_available_kernel(ids)` | — | yes; terminal/unknown selectable, busy raises `KernelBusyError` | yes |
| `wait_until_complete(...)` | — | yes; separate queue/unknown timeouts; raises on cancel; returns `complete`/`error` | yes |
| `cancel() -> bool` | — | yes; `kaggle kernels delete`, confirms prompt, deletes kernel | yes, but only with per-job kernel IDs |
| `download_output(output_file, dest_dir) -> Path` | — | yes; `kaggle kernels output <kernel>` then unique filename lookup | yes; hash/manifest validation must be added by caller |
| `run_python(source, *, kernel_id=None, kernel_ids=None, output_file, accelerator=..., ...) -> bytes` | — | yes; selects/reuses kernel, creates metadata, deploys, waits, downloads | partial: no `dataset_sources`, no run identity |
| `count_running_jobs(...)`, `wait_for_resource(...)`, `async_wait_for_resource(...)` | yes | yes | optional; account concurrency guard |
| `poll_until_complete(...)`, `async_poll_until_complete(...)` | yes | yes | no; unbounded polling, no queue timeout |
| `get_logs(...)`, `stream_logs(...)` | yes | yes | diagnostics only; logs are untrusted and may contain transcript text |
| `python_to_notebook`, `edit_notebook_params` | yes | yes | indirect via `deploy`/`run_python` |
| `deploy(..., dataset_sources=..., kernel_id=..., accelerator=..., enable_gpu=..., enable_internet=...)` | yes | yes | yes; only connector path that can attach a dataset |
| `create_metadata(..., is_private=True, dataset_sources=..., accelerator=...)` | yes | yes | yes; private script metadata |
| `download_results(dest, **kwargs)` | yes | yes | no; uses `SelectiveDownloader` image defaults and file-count stability |

### `kaggle_connector.auth`

| API | master | pinned | Notes |
|---|---|---|---|
| `get_kaggle_username()` | — | yes; lazy `kaggle` import; raises `KaggleConfigurationError` | reuse for preflight |
| `DatasetManager.sync_dataset(dataset_id, files, version_notes)` | yes | yes | creates private dataset (`public=False`) or new version; returns bool only |
| dataset readiness wait | — | — | gap |
| dataset version/id return | — | — | gap |
| dataset deletion | — | — | gap; raw `KaggleApi.dataset_delete` exists |
| ownership/visibility check | — | — | gap; dataset ID is caller-provided |

`sync_dataset` implementation details:
- copies files into a temp dir, writes `dataset-metadata.json` with `title=<slug>`, `id=<dataset_id>`, `licenses=[CC0-1.0]`;
- calls `KaggleApi.dataset_status` to test existence, then `dataset_create_version(..., dir_mode="skip")` or `dataset_create_new(..., public=False)`;
- existence detection is string matching (`"404"` / `"Not Found"`) on any exception;
- no retry, no status polling, no version number, no cleanup.
- `KaggleApi.dataset_status` exists in kaggle 1.8.4 and returns a status name; `KaggleApi.dataset_delete(owner, slug, no_confirm)` exists.

### `kaggle_connector.downloader`

| API | Behaviour | Reuse |
|---|---|---|
| `SelectiveDownloader(kernel_id, dest, file_types)` | defaults to `IMAGE_EXTENSIONS` | no |
| `download_images(...)` | re-runs `kaggle kernels output`, stops on expected count or stable file count, returns bool | no; file-count-only success is explicitly rejected by the plan |

### `kaggle_connector.config`, `errors`, `utils.cli`

| API | Behaviour |
|---|---|
| `load_config(path=None)` | YAML over defaults (`gpu_limit=2`, 30 min deploy, 60 s poll/retry); not used by `JobManager.run_python` |
| Errors | `KaggleConnectorError`, `KaggleJobError`, `KernelQueuedTimeout`, `KernelBusyError`, `KaggleConfigurationError` |
| `run_kaggle_cli(args, timeout=30, input_text=None, env=None)` | pinned adds UTF-8 child env and stdin; master lacks both |
| `get_kaggle_command()` | `sys.executable -m kaggle.cli`, poetry fallback, `kaggle` binary |

## What VoiceGenHub actually reuses

- `providers/qwen.py` and `providers/chatterbox.py` call `JobManager().run_python(...)` with a rendered runner template, `kernel_ids=[username/slug, ...]`, `output_file`, accelerator, queue timeout, attempts and poll interval.
- They do **not** use dataset staging. Qwen voice-clone reference audio is base64-embedded in notebook source (limit 700 KB encoded), which is explicitly disallowed for VoiceDetectHub audio.
- They validate credentials with `get_kaggle_username()` before submission.
- No connector code is vendored or modified; pin is `db07d9f`.
- VoiceGenHub compatibility surface is narrow: `JobManager`, `JobManager.run_python`, `get_kaggle_username`, `KaggleJobError`/`KernelQueuedTimeout` propagation. Any connector change must keep these working.

## Gaps for VoiceDetectHub

1. **Dataset attachment missing from `run_python`.** `run_python` calls `create_metadata` without `dataset_sources`, so a staged private dataset cannot be attached through the high-level API. `deploy(dataset_sources=...)` can, but then queue retry/polling/download must be composed from connector primitives.
2. **No dataset lifecycle contract.** No readiness wait, version/ref return, ownership/visibility assertion or deletion helper. `sync_dataset` returns only bool.
3. **No run identity.** `run_python` returns bytes, not kernel ID/version/timestamps. `kernels status` is per kernel, not per run. Immediately after push, a previous `complete` status can be observed; a stale output can be downloaded. A fresh per-submission nonce in the runner source plus a completion manifest is required and must be validated by VoiceDetectHub.
4. **No artifact integrity.** `download_output` checks filename uniqueness only; no SHA-256, schema version, job ID, input hash or timestamp validation.
5. **Cancellation granularity.** `cancel()` deletes the whole kernel. Safe only with a unique kernel per job; it must never target a shared VoiceGenHub kernel.
6. **Queue retry is the only retry.** `run_python` retries `KernelQueuedTimeout` up to `max_attempts` and redeploys the same kernel; it does not retry transient upload/download errors and does not reconcile ambiguous submissions.
7. **`download_results` is unsuitable** (image defaults, file-count success). Use `download_output` into a fresh temp dir.
8. **Logs are unsafe by default.** `get_logs` returns all `.log`/`.txt` outputs. Transcript content could appear if the runner writes it; runner must not log transcripts and VoiceDetectHub must sanitize diagnostics.
9. **No cancellation-request state or resume.** Terminal statuses are `complete`, `error`, `cancel_acknowledged`, `cancelled`; there is no nonterminal "cancel requested" tracking or resume-before-redeploy logic.
10. **Dataset metadata is minimal.** Private creation is correct, but title/license are fixed and there is no per-job description. Kaggle dataset retention/deletion limits are unverified.
11. **Config file is unused by the job API.** Deadlines/attempts must be passed explicitly by VoiceDetectHub.

## Reuse decision (proposed, for VDH-003)

- Keep connector pinned at `db07d9f`; do not fork or vendor it.
- Use `DatasetManager.sync_dataset` for private staging, with VoiceDetectHub-owned unique dataset IDs and a readiness/ownership check around it.
- Use connector `create_metadata`/`deploy`/`wait_until_complete`/`download_output`/`cancel` for dataset-attached runs. Do not call Kaggle CLI from VoiceDetectHub.
- Add a completion manifest and per-submission nonce to the runner; validate job ID, attempt, nonce, input SHA-256, result SHA-256 and schema version before accepting output.
- Prefer a unique kernel per job (`<username>/vdh-<jobid>`) so cancellation cannot affect VoiceGenHub or other jobs. Reuse only if a safe lease mechanism is proven.
- Request an upstream connector change (separate, authorized) to add `dataset_sources` and run identity to `run_python`; until then, compose the documented primitives.
- Never use `SelectiveDownloader` for transcript retrieval.

## Verification performed

Static only:
- read all pinned connector modules from `voicegenhub/.venv/Lib/site-packages/kaggle_connector/`;
- diffed master vs pinned (`git diff master db07d9f`);
- read VoiceGenHub `providers/qwen.py`, `providers/chatterbox.py`, `runners/qwen_kaggle.py`, `docs/kaggle_gpu.md`, tests and `pyproject.toml`;
- confirmed `kaggle` 1.8.4 exposes `dataset_status`, `dataset_delete`, `kernels_status`, `kernels_output`;
- confirmed Kaggle credentials exist and authenticate locally (no secrets read or printed).

Not verified: private dataset creation/readiness/attachment/deletion, GPU runtime, retention, live cancellation. Those require explicit live authorization (VDH-002/VDH-013).
