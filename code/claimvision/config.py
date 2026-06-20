"""Validated, immutable configuration for every ClaimVision subsystem."""

from __future__ import annotations

from pathlib import Path
from typing import Final, Literal, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from claimvision.configuration_errors import (
    DatasetConfigurationError as DatasetConfigurationError,
)

CODE_ROOT: Final = Path(__file__).resolve().parents[1]
PROJECT_ROOT: Final = CODE_ROOT.parent
ENV_FILE: Final = CODE_ROOT / ".env"
DATASET_DIR: Final = PROJECT_ROOT / "dataset"
MEBIBYTE: Final = 1024 * 1024
GIBIBYTE: Final = 1024 * MEBIBYTE
DEFAULT_BUFFER_LIMIT_BYTES: Final = 50 * MEBIBYTE
DEFAULT_POOL_CACHE_LIMIT_BYTES: Final = 4 * DEFAULT_BUFFER_LIMIT_BYTES
DEFAULT_PROCESS_RSS_LIMIT_BYTES: Final = 8 * GIBIBYTE
DEFAULT_IMAGE_EDGE_PIXELS: Final = 2048
DEFAULT_VIDEO_FRAME_LIMIT, MAX_VIDEO_FRAME_LIMIT = 8, 32
DEFAULT_VIDEO_SCAN_FRAME_LIMIT: Final = 300
DEFAULT_WEB_RESPONSE_LIMIT_BYTES, MAX_WEB_EXTRACTED_CHARS = MEBIBYTE, 50_000
DEFAULT_MEMORY_LEAK_THRESHOLD_BYTES: Final = MEBIBYTE
DEFAULT_TRACEMALLOC_FRAMES, DEFAULT_TOP_ALLOCATION_COUNT = 10, 10
DEFAULT_RSS_SAMPLE_INTERVAL_SECONDS: Final = 0.05
FILE_SIGNATURE_READ_BYTES: Final = 4096
DEFAULT_EXIF_METADATA_LIMIT_BYTES: Final = 2 * MEBIBYTE
RGB_CHANNEL_COUNT: Final = 3
IMAGE_DECODE_THREAD_COUNT: Final = 1
IMAGE_CODEC_OVERHEAD_BYTES: Final = 8 * MEBIBYTE
MIN_REDUCED_IMAGE_EDGE_RATIO: Final = 0.8
DEFAULT_DOMINANT_COLOR_COUNT, MAX_DOMINANT_COLOR_COUNT = 5, 16
DEFAULT_COLOR_QUANTIZATION_BITS: Final = 5
MAX_COLOR_QUANTIZATION_BITS: Final = 6
DEFAULT_COLOR_SAMPLE_PIXELS: Final = 65_536
MAX_COLOR_SAMPLE_PIXELS: Final = 262_144
DEFAULT_COLOR_GRID_SIZE: Final = 8
MAX_COLOR_GRID_SIZE: Final = 32
DEFAULT_COLOR_ANOMALY_THRESHOLD: Final = 0.72
DEFAULT_COLOR_MAD_FLOOR: Final = 4.0
DEFAULT_COLOR_ANOMALY_SCALE: Final = 3.0
DEPTH_MODEL_REPO_ID: Final = "onnx-community/depth-anything-v2-small"
DEPTH_MODEL_REVISION: Final = "64fe43eba7f8a384b02fe3fadaa26cbba35548d8"
DEPTH_MODEL_FILENAME: Final = "onnx/model_quantized.onnx"
DEPTH_MODEL_SHA256: Final = (
    "fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d")
DEPTH_MODEL_SIZE_BYTES: Final = 27_258_801
DEPTH_INPUT_SIZE: Final = 518
DEPTH_SIZE_MULTIPLE: Final = 14
DEPTH_IMAGE_MEAN: Final = (0.485, 0.456, 0.406)
DEPTH_IMAGE_STD: Final = (0.229, 0.224, 0.225)
DEFAULT_DEPTH_PERCENTILES: Final = (2.0, 98.0)
DEFAULT_DEPTH_SURFACE_MAD_FLOOR: Final = 0.01
DEFAULT_TEXTURE_ORIENTATIONS: Final = (0.0, 45.0, 90.0, 135.0)
DEFAULT_TEXTURE_KERNEL_SIZE, MAX_TEXTURE_KERNEL_SIZE = 15, 31
DEFAULT_TEXTURE_SIGMA: Final = 3.0
DEFAULT_TEXTURE_WAVELENGTH: Final = 8.0
DEFAULT_TEXTURE_ASPECT_RATIO: Final = 0.5
DEFAULT_TEXTURE_EDGE_PIXELS, MAX_TEXTURE_EDGE_PIXELS = 1024, 1536
MAX_TEXTURE_ORIENTATION_COUNT: Final = 8
DEFAULT_TEXTURE_MAD_FLOOR: Final = 0.5
DEFAULT_TEXTURE_PATTERN_THRESHOLD: Final = 0.55
DEFAULT_EDGE_CANNY_SIGMA: Final = 0.33
DEFAULT_EDGE_BLUR_KERNEL, DEFAULT_EDGE_CLOSE_KERNEL = 5, 3
DEFAULT_EDGE_MIN_AREA_FRACTION: Final = 0.0005
DEFAULT_EDGE_MAX_AREA_FRACTION: Final = 0.75
DEFAULT_EDGE_BOUNDARY_LIMIT, DEFAULT_EDGE_POLYGON_POINT_LIMIT = 32, 32
DEFAULT_EDGE_DENSITY_MAD_FLOOR: Final = 0.002
MAX_EDGE_KERNEL_SIZE, MAX_EDGE_OUTPUT_LIMIT = 15, 64
EDGE_ANALYSIS_MAX_PIXELS: Final = 768
DEFAULT_EDGE_CANNY_APERTURE: Final = 3
MAX_EDGE_COMPONENT_SCAN: Final = 256
EDGE_WORST_CASE_BYTES_PER_PIXEL: Final = 50
DEFAULT_EDGE_POLYGON_EPSILON: Final = 0.01
DEFAULT_EDGE_BOUNDARY_IOU_THRESHOLD: Final = 0.6
DEFAULT_CORRELATION_WEIGHTS: Final = (1.0, 1.0, 1.0, 1.0)
MAX_CORRELATION_REGION_COUNT: Final = 64
DEFAULT_GEMINI_MODEL: Final = "gemini-3.5-flash"
DEFAULT_GEMINI_RPM, DEFAULT_GEMINI_RPD, DEFAULT_GEMINI_MAX_RETRIES = 15, 1500, 3
DEFAULT_GEMINI_TIMEOUT_SECONDS, DEFAULT_GEMINI_BACKOFF_SECONDS = 60.0, 1.0
DEFAULT_WEB_TIMEOUT_SECONDS, DEFAULT_WEB_CRAWL_DELAY_SECONDS = 20.0, 1.0
DEFAULT_WEB_SEARCH_RESULTS, MAX_WEB_SEARCH_RESULTS, DEFAULT_WEB_REDIRECTS = 5, 10, 3
MAX_WEB_QUERY_CHARS, MAX_WEB_HOST_CACHE = 512, 64
WEB_USER_AGENT: Final = "ClaimVision/0.1 (local evidence research)"
DEFAULT_CHROMA_COLLECTION: Final = "claimvision_cases"
STATE_SCHEMA_VERSION, MAX_STATE_MESSAGES, MAX_STATE_ERRORS = 1, 64, 32
MAX_STATE_TEXT_CHARS, MAX_STATE_IMAGES, MAX_AGENT_PROMPT_CHARS = 20_000, 32, 120_000
MAX_STATE_ID_CHARS, MAX_STATE_CODE_CHARS = 128, 64
MAX_STATE_PATH_CHARS, MAX_INTERPRETED_PARTS, MAX_STATE_REQUIREMENTS = 1_024, 8, 64
MAX_STATE_ISSUE_CHARS, MAX_RETRIEVED_SUMMARY_CHARS = 1_000, 5_000
MAX_TOOL_CSV_ROWS, DEFAULT_RAG_RESULT_LIMIT = 10_000, 5
RAG_EMBEDDING_DIMENSIONS, RAG_INDEX_BATCH_SIZE, RAG_SCHEMA_VERSION = 384, 16, 1
MAX_RAG_DOCUMENT_CHARS, MAX_RAG_FEATURES = 40_000, 20_000
DEFAULT_ROUTER_CONFIDENCE, DEFAULT_MAX_AGENT_ITERATIONS = 0.72, 8
DEFAULT_MAX_REFLECTIONS, DEFAULT_RISK_REFLECTIONS = 2, 1
_PATH_FIELDS: Final = tuple(
    "claims_file sample_claims_file user_history_file evidence_requirements_file "
    "images_dir output_file cache_dir checkpoint_dir model_dir chroma_dir".split())


class Settings(BaseSettings):
    """Load ClaimVision settings from defaults, environment, and ``.env``."""

    model_config = SettingsConfigDict(
        env_file=ENV_FILE, env_file_encoding="utf-8", env_ignore_empty=True,
        case_sensitive=False, extra="ignore", frozen=True)
    environment: Literal["development", "evaluation", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    gemini_api_key: SecretStr | None = None
    gemini_model: str = Field(default=DEFAULT_GEMINI_MODEL, min_length=1)
    gemini_requests_per_minute: int = Field(default=DEFAULT_GEMINI_RPM, ge=1)
    gemini_requests_per_day: int = Field(default=DEFAULT_GEMINI_RPD, ge=1)
    gemini_timeout_seconds: float = Field(default=DEFAULT_GEMINI_TIMEOUT_SECONDS, gt=0)
    gemini_max_retries: int = Field(default=DEFAULT_GEMINI_MAX_RETRIES, ge=0, le=3)
    gemini_backoff_seconds: float = Field(
        default=DEFAULT_GEMINI_BACKOFF_SECONDS, gt=0)
    claims_file: Path = DATASET_DIR / "claims.csv"
    sample_claims_file: Path = DATASET_DIR / "sample_claims.csv"
    user_history_file: Path = DATASET_DIR / "user_history.csv"
    evidence_requirements_file: Path = DATASET_DIR / "evidence_requirements.csv"
    images_dir: Path = DATASET_DIR / "images"
    output_file: Path = PROJECT_ROOT / "output.csv"
    cache_dir: Path = CODE_ROOT / ".cache"
    checkpoint_dir: Path = CODE_ROOT / "checkpoints"
    model_dir: Path = CODE_ROOT / "models"
    chroma_dir: Path = CODE_ROOT / ".cache" / "chroma"
    chroma_collection: str = Field(default=DEFAULT_CHROMA_COLLECTION, min_length=1)
    max_transient_buffer_bytes: int = Field(
        default=DEFAULT_BUFFER_LIMIT_BYTES, ge=MEBIBYTE)
    max_process_rss_bytes: int = Field(
        default=DEFAULT_PROCESS_RSS_LIMIT_BYTES, ge=DEFAULT_BUFFER_LIMIT_BYTES
    )
    max_pool_cache_bytes: int = Field(default=DEFAULT_POOL_CACHE_LIMIT_BYTES, ge=0)
    memory_leak_threshold_bytes: int = Field(
        default=DEFAULT_MEMORY_LEAK_THRESHOLD_BYTES, ge=0)
    tracemalloc_frames: int = Field(default=DEFAULT_TRACEMALLOC_FRAMES, ge=1)
    memory_top_allocation_count: int = Field(default=DEFAULT_TOP_ALLOCATION_COUNT, ge=1)
    rss_sample_interval_seconds: float = Field(
        default=DEFAULT_RSS_SAMPLE_INTERVAL_SECONDS, gt=0)
    max_image_edge_pixels: int = Field(
        default=DEFAULT_IMAGE_EDGE_PIXELS, ge=64, le=8192)
    video_frame_limit: int = Field(
        default=DEFAULT_VIDEO_FRAME_LIMIT, ge=1, le=MAX_VIDEO_FRAME_LIMIT)
    video_scan_frame_limit: int = Field(
        default=DEFAULT_VIDEO_SCAN_FRAME_LIMIT, ge=1, le=10_000)
    web_timeout_seconds: float = Field(default=DEFAULT_WEB_TIMEOUT_SECONDS, gt=0)
    web_response_limit_bytes: int = Field(
        default=DEFAULT_WEB_RESPONSE_LIMIT_BYTES, ge=MEBIBYTE)

    @field_validator("gemini_api_key", mode="before")
    @classmethod
    def normalize_api_key(cls, value: object) -> object:
        """Treat blank API keys as absent without exposing their contents."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator(*_PATH_FIELDS, mode="after")
    @classmethod
    def resolve_project_path(cls, value: Path) -> Path:
        """Resolve relative configured paths against the repository root."""
        if value.is_absolute():
            return value.resolve()
        return (PROJECT_ROOT / value).resolve()

    @model_validator(mode="after")
    def validate_memory_limits(self) -> Self:
        """Reject a transient buffer limit that exhausts the RSS budget."""
        if self.max_transient_buffer_bytes >= self.max_process_rss_bytes:
            raise ValueError("Transient buffer limit must be lower than process RSS limit")  # noqa: E501
        if self.max_pool_cache_bytes >= self.max_process_rss_bytes:
            raise ValueError("Pool cache limit must be lower than process RSS limit")
        return self

    @property
    def required_dataset_files(self) -> tuple[Path, ...]:
        """Return input files required before claim processing can start."""
        return (self.claims_file, self.sample_claims_file, self.user_history_file,
                self.evidence_requirements_file)

    @property
    def runtime_directories(self) -> tuple[Path, ...]:
        """Return directories that later pipeline stages create on demand."""
        return self.cache_dir, self.checkpoint_dir, self.model_dir, self.chroma_dir

    def validate_dataset_files(self) -> None:
        """Raise a typed error when required dataset inputs are missing."""
        missing = tuple(path for path in self.required_dataset_files if not path.is_file())  # noqa: E501
        if missing:
            raise DatasetConfigurationError(missing)


def load_settings() -> Settings:
    """Build one immutable settings object from environment and ``.env``."""
    return Settings()
