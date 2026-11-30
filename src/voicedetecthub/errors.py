"""Actionable error taxonomy for VoiceDetectHub.

Errors carry a stable ``code`` and an optional ``hint`` so the CLI can print a
short, actionable message without leaking credentials or transcript content.
"""

from __future__ import annotations


class VoiceDetectHubError(Exception):
    """Base class for all VoiceDetectHub failures."""

    code = "VDH_ERROR"
    exit_code = 1

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint

    def __str__(self) -> str:
        if self.hint:
            return f"{self.message}\nHint: {self.hint}"
        return self.message


class ConfigurationError(VoiceDetectHubError):
    code = "VDH_CONFIG"
    exit_code = 2


class RequestValidationError(VoiceDetectHubError):
    code = "VDH_REQUEST"
    exit_code = 2


class UnsupportedOptionError(RequestValidationError):
    code = "VDH_UNSUPPORTED_OPTION"


class MediaError(VoiceDetectHubError):
    code = "VDH_MEDIA"
    exit_code = 3


class MediaNotFoundError(MediaError):
    code = "VDH_MEDIA_NOT_FOUND"


class MediaTooLargeError(MediaError):
    code = "VDH_MEDIA_TOO_LARGE"


class UnsupportedMediaError(MediaError):
    code = "VDH_MEDIA_UNSUPPORTED"


class CorruptMediaError(MediaError):
    code = "VDH_MEDIA_CORRUPT"


class MediaToolUnavailableError(MediaError):
    code = "VDH_MEDIA_TOOL_MISSING"


class BackendError(VoiceDetectHubError):
    code = "VDH_BACKEND"
    exit_code = 4


class LocalBackendError(BackendError):
    code = "VDH_LOCAL"


class RemoteBackendError(BackendError):
    code = "VDH_REMOTE"


class CredentialsError(RemoteBackendError):
    code = "VDH_CREDENTIALS"


class StagingError(RemoteBackendError):
    code = "VDH_STAGING"


class SubmissionError(RemoteBackendError):
    code = "VDH_SUBMISSION"


class PollingError(RemoteBackendError):
    code = "VDH_POLLING"


class CancellationError(RemoteBackendError):
    code = "VDH_CANCEL"


class ArtifactError(RemoteBackendError):
    code = "VDH_ARTIFACT"


class StaleArtifactError(ArtifactError):
    code = "VDH_ARTIFACT_STALE"


class ArtifactHashMismatchError(ArtifactError):
    code = "VDH_ARTIFACT_HASH"


class ExportError(VoiceDetectHubError):
    code = "VDH_EXPORT"
    exit_code = 5
