"""VoiceDetectHub: local and Kaggle Whisper ASR."""

from importlib.metadata import PackageNotFoundError, version

from .config import Settings
from .engine import transcribe
from .errors import VoiceDetectHubError
from .schemas import Backend, OutputFormat, TranscriptionRequest, TranscriptionResult

try:
    __version__ = version("voicedetecthub")
except PackageNotFoundError:
    __version__ = "0.1.0"

__all__ = [
    "Backend",
    "OutputFormat",
    "Settings",
    "TranscriptionRequest",
    "TranscriptionResult",
    "VoiceDetectHubError",
    "__version__",
    "transcribe",
]
