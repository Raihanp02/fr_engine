"""Exceptions raised by the library. Catch FaceRecError to catch all of them."""
from __future__ import annotations


class FaceRecError(Exception):
    """Base class for every error this library raises on purpose."""


class ModelNotFoundError(FaceRecError, FileNotFoundError):
    """A model file is missing and could not be downloaded.

    Also a FileNotFoundError, so existing `except FileNotFoundError` handlers still catch it.
    """


class EnrollmentError(FaceRecError):
    """An image could not be enrolled. `.reason` is a short code such as
    "no_face", "multiple_faces", "too_turned" or "face_too_small"."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason