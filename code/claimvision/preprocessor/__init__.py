"""Media detection, decoding, normalization, and metadata analysis."""

from claimvision.preprocessor.errors import (
    EmptyMediaFileError,
    ExifAnalysisError,
    ExifDecodeError,
    ExifMetadataLimitError,
    ExifUnsupportedMediaError,
    FileDetectionError,
    ImageConversionError,
    ImageDecodeError,
    ImageMemoryBudgetError,
    MediaChangedError,
    MediaFileNotFoundError,
    MediaFileUnreadableError,
    MediaPathOutsideRootError,
    NonImageMediaError,
    NonVideoMediaError,
    UnreleasedVideoFrameError,
    UnsupportedMediaFormatError,
    VideoDecodeError,
    VideoExtractionError,
)
from claimvision.preprocessor.exif_analyzer import ExifAnalyzer
from claimvision.preprocessor.exif_models import (
    ExifReport,
    GPSCoordinates,
    ManipulationSignal,
)
from claimvision.preprocessor.file_detector import FileDetector, detect_signature
from claimvision.preprocessor.image_converter import ImageConverter
from claimvision.preprocessor.models import DetectedFile, MediaFormat, MediaKind
from claimvision.preprocessor.video_extractor import VideoExtractor
from claimvision.preprocessor.video_models import ExtractedVideoFrame

__all__ = [
    "DetectedFile",
    "EmptyMediaFileError",
    "ExifAnalysisError",
    "ExifAnalyzer",
    "ExifDecodeError",
    "ExifMetadataLimitError",
    "ExifReport",
    "ExifUnsupportedMediaError",
    "ExtractedVideoFrame",
    "FileDetectionError",
    "FileDetector",
    "ImageConversionError",
    "ImageConverter",
    "ImageDecodeError",
    "ImageMemoryBudgetError",
    "GPSCoordinates",
    "ManipulationSignal",
    "MediaChangedError",
    "MediaFileNotFoundError",
    "MediaFileUnreadableError",
    "MediaFormat",
    "MediaKind",
    "MediaPathOutsideRootError",
    "NonImageMediaError",
    "NonVideoMediaError",
    "UnsupportedMediaFormatError",
    "UnreleasedVideoFrameError",
    "VideoDecodeError",
    "VideoExtractionError",
    "VideoExtractor",
    "detect_signature",
]
