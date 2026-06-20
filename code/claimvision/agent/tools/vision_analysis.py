"""One-view multimodal analysis shared by image and streamed video tools."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from claimvision.agent.enums import EvidenceStage
from claimvision.agent.tools.protocols import DepthAnalyzerProtocol
from claimvision.memory import ImageView
from claimvision.vision import (
    ColorAnalysis,
    ColorAnalyzer,
    DepthAnalysis,
    EdgeAnalysis,
    EdgeDetector,
    SignalCorrelation,
    SignalCorrelator,
    TextureAnalysis,
    TextureAnalyzer,
)

SIGNAL_STAGES: Final = frozenset(
    {
        EvidenceStage.COLOR_ANALYZED,
        EvidenceStage.DEPTH_ANALYZED,
        EvidenceStage.TEXTURE_ANALYZED,
        EvidenceStage.EDGE_ANALYZED,
        EvidenceStage.CORRELATED,
    }
)


@dataclass(frozen=True, slots=True)
class FrameSignals:
    """Serializable vision products for one borrowed image or video frame."""

    color: ColorAnalysis
    depth: DepthAnalysis
    texture: TextureAnalysis
    edge: EdgeAnalysis
    correlation: SignalCorrelation


def analyze_view(
    view: ImageView,
    color_analyzer: ColorAnalyzer,
    depth_analyzer: DepthAnalyzerProtocol,
    texture_analyzer: TextureAnalyzer,
    edge_detector: EdgeDetector,
    correlator: SignalCorrelator,
) -> FrameSignals:
    """Run four bounded analyzers and fuse results before releasing the view."""
    color = color_analyzer.analyze(view)
    depth = depth_analyzer.analyze(view)
    texture = texture_analyzer.analyze(view)
    edge = edge_detector.analyze(view)
    correlation = correlator.correlate(color, depth, texture, edge)
    return FrameSignals(color, depth, texture, edge, correlation)
