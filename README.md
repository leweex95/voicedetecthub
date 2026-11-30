# VoiceDetectHub

Whisper ASR package with local CPU/CUDA inference and an explicit Kaggle GPU
backend. Kaggle is an execution backend, not an ASR provider; connector code is
shared from `kaggle-gpu-connector`.

## Install

```bash
pip install voicedetecthub
pip install 'voicedetecthub[local]'      # faster-whisper + media support
pip install 'voicedetecthub[kaggle]'     # Kaggle connector + media support
pip install 'voicedetecthub[all]'
```

## CLI

```bash
voicedetecthub transcribe recording.mp3 --backend local --model small --language hu
voicedetecthub transcribe sample.wav --backend local --format srt --output transcript.srt
```

The default backend is local. Remote processing requires `--backend kaggle`.

## Development

```bash
poetry install
poetry run pytest
poetry build
```

Live Kaggle tests are opt-in and require explicit authorization.
