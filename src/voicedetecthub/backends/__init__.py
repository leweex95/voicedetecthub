"""Execution backends. Model/provider choice is separate from execution."""

from .local import LocalBackend

__all__ = ["LocalBackend"]
