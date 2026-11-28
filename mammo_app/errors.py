"""Exceptions that carry a message meant to be shown to the user."""


class MammoAppError(Exception):
    """Base class for all user-facing errors of the app."""


class ImageLoadError(MammoAppError):
    """The uploaded file could not be read as a DICOM or a regular image."""


class ModelLoadError(MammoAppError):
    """A checkpoint could not be found or loaded."""