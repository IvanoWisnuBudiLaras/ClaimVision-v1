"""Local color, depth, texture, edge, and signal analysis."""

from claimvision.vision.color_analyzer import ColorAnalyzer
from claimvision.vision.color_models import (
    ColorAnalysis,
    ColorAnomalyCell,
    DominantColor,
)
from claimvision.vision.correlation_models import (
    CellReference,
    CorrelatedCell,
    CorrelatedPattern,
    CorrelatedRegion,
    SignalCorrelation,
    SignalWeights,
    VisionSignal,
)
from claimvision.vision.correlator import SignalCorrelator
from claimvision.vision.depth_analyzer import DepthAnalyzer
from claimvision.vision.depth_model import DepthModelLoader
from claimvision.vision.depth_models import DepthAnalysis, DepthCell, DepthModelSpec
from claimvision.vision.edge_detector import EdgeDetector
from claimvision.vision.edge_models import (
    BoundaryCandidate,
    BoundaryPoint,
    EdgeAnalysis,
    EdgeCell,
)
from claimvision.vision.errors import (
    DepthAnalysisError,
    DepthInferenceError,
    DepthModelIntegrityError,
    DepthModelUnavailableError,
    DepthSessionError,
    EdgeAnalysisError,
    SignalCorrelationError,
    TextureAnalysisError,
)
from claimvision.vision.texture_analyzer import TextureAnalyzer
from claimvision.vision.texture_models import (
    OrientationResponse,
    TextureAnalysis,
    TextureCell,
    TexturePattern,
)

__all__ = [
    "BoundaryCandidate",
    "BoundaryPoint",
    "CellReference",
    "ColorAnalysis",
    "ColorAnalyzer",
    "ColorAnomalyCell",
    "CorrelatedCell",
    "CorrelatedPattern",
    "CorrelatedRegion",
    "DepthAnalysis",
    "DepthAnalysisError",
    "DepthAnalyzer",
    "DepthCell",
    "DepthInferenceError",
    "DepthModelIntegrityError",
    "DepthModelLoader",
    "DepthModelSpec",
    "DepthModelUnavailableError",
    "DepthSessionError",
    "DominantColor",
    "EdgeAnalysis",
    "EdgeAnalysisError",
    "EdgeCell",
    "EdgeDetector",
    "OrientationResponse",
    "SignalCorrelation",
    "SignalCorrelationError",
    "SignalCorrelator",
    "SignalWeights",
    "TextureAnalysis",
    "TextureAnalysisError",
    "TextureAnalyzer",
    "TextureCell",
    "TexturePattern",
    "VisionSignal",
]
