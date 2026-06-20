"""Production construction boundary for the resource-owning VisionTool."""

from claimvision.agent.tools.vision import VisionTool
from claimvision.config import Settings
from claimvision.vision import DepthAnalyzer, DepthModelLoader


def create_vision_tool(
    settings: Settings, *, allow_model_download: bool = False
) -> VisionTool:
    """Create a fully owned tool from settings without implicit network access."""
    loader = DepthModelLoader(
        settings.model_dir, allow_download=allow_model_download
    )
    depth = DepthAnalyzer(
        loader.create_session(),
        spec=loader.spec,
        max_buffer_bytes=settings.max_transient_buffer_bytes,
    )
    return VisionTool(
        settings.images_dir,
        depth,
        max_edge_pixels=settings.max_image_edge_pixels,
        max_buffer_bytes=settings.max_transient_buffer_bytes,
        video_frame_limit=settings.video_frame_limit,
        video_scan_limit=settings.video_scan_frame_limit,
    )
