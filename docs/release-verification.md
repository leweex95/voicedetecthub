# Release verification

## Offline checks

Run these on every change:

```bash
poetry install --with dev --all-extras
poetry run pytest
poetry build
```

## Live checks (opt-in only)

Live Kaggle checks require explicit authorization and `VDH_LIVE=1`. They must use
synthetic or authorized fixtures only and must record GPU/runtime, job identity
correlation, duration and outcome.

Required live scenarios:

- short-file GPU transcription
- long-audio (>= 60 minutes) transcription
- interrupted job resume without duplicate deployment
- cancellation of an owned job only
- cleanup status after success and failure

## Documented limits

- GPU availability, queue time and session limits depend on Kaggle.
- Private dataset deletion is best-effort; platform retention limitations apply.
- Remote processing requires the optional kaggle extra and a configured account.
- Local CPU uses int8; CUDA is never silently substituted for CPU.
- No real-time streaming, speaker diarization or HTTP API is included.
- Input size and duration limits are enforced locally before upload.
