"""Typed media detection and preprocessing failures."""

from pathlib import Path


class FileDetectionError(RuntimeError):
    """Base exception for media file detection failures."""


class MediaFileNotFoundError(FileDetectionError):
    """Raised when a requested media path does not exist."""


class MediaFileUnreadableError(FileDetectionError):
    """Raised when a media path is not a readable regular file."""


class EmptyMediaFileError(FileDetectionError):
    """Raised when a media file has no signature bytes."""


class MediaPathOutsideRootError(FileDetectionError):
    """Raised when resolved media escapes the configured allowed root."""


class UnsupportedMediaFormatError(FileDetectionError):
    """Raised when strict detection receives an unknown file signature."""

    __slots__ = ("path",)

    def __init__(self, path: Path) -> None:
        """Store the rejected path without reading more file content."""
        self.path = path
        super().__init__(f"Unsupported media format: {path}")


class ImageConversionError(RuntimeError):
    """Base exception for secure image normalization failures."""


class NonImageMediaError(ImageConversionError):
    """Raised when image conversion receives another media kind."""


class MediaChangedError(ImageConversionError):
    """Raised when a file differs from its prior detection result."""


class ImageDecodeError(ImageConversionError):
    """Raised when an image codec cannot produce valid pixels."""


class ImageMemoryBudgetError(ImageConversionError):
    """Raised before decoding would exceed the transient memory budget."""


class VideoExtractionError(RuntimeError):
    """Base exception for bounded video frame extraction failures."""


class NonVideoMediaError(VideoExtractionError):
    """Raised when frame extraction receives another media kind."""


class VideoDecodeError(VideoExtractionError):
    """Raised when a video container or frame cannot be decoded."""


class UnreleasedVideoFrameError(VideoExtractionError):
    """Raised when iteration advances before releasing the prior frame."""


class ExifAnalysisError(RuntimeError):
    """Base exception for bounded image metadata analysis failures."""


class ExifUnsupportedMediaError(ExifAnalysisError):
    """Raised when EXIF analysis receives a non-image media kind."""


class ExifDecodeError(ExifAnalysisError):
    """Raised when image metadata cannot be decoded safely."""


class ExifMetadataLimitError(ExifAnalysisError):
    """Raised when an EXIF payload or ISO container exceeds its budget."""
