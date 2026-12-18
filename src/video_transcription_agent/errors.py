"""Domain exceptions for media extraction."""


class VTAError(Exception):
    """Base exception for expected application errors."""


class DependencyError(VTAError):
    """Raised when FFmpeg tools are unavailable."""


class MediaProbeError(VTAError):
    """Raised when media metadata cannot be read."""


class NoAudioStreamError(VTAError):
    """Raised when the input contains no audio stream."""


class ExtractionError(VTAError):
    """Raised when audio extraction or output validation fails."""


class OutputExistsError(VTAError):
    """Raised to prevent accidental output overwrite."""
