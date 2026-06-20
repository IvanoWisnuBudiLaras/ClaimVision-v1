"""Typed failures for local vision model loading and inference."""


class DepthAnalysisError(RuntimeError):
    """Base exception for depth model and surface analysis failures."""


class DepthModelUnavailableError(DepthAnalysisError):
    """Raised when pinned model weights are unavailable offline."""


class DepthModelIntegrityError(DepthAnalysisError):
    """Raised when model size, path, or SHA-256 verification fails."""


class DepthSessionError(DepthAnalysisError):
    """Raised when ONNX Runtime cannot create a valid CPU session."""


class DepthInferenceError(DepthAnalysisError):
    """Raised when model execution or output validation fails."""


class TextureAnalysisError(RuntimeError):
    """Raised when bounded Gabor texture analysis cannot complete safely."""


class EdgeAnalysisError(RuntimeError):
    """Raised when bounded Canny or contour analysis cannot complete safely."""


class SignalCorrelationError(RuntimeError):
    """Raised when vision signals cannot be aligned or fused safely."""
