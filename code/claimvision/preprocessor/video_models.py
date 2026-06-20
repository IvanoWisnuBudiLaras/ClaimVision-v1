"""Owned frame result types for streaming video extraction."""

from __future__ import annotations

from dataclasses import dataclass
from types import TracebackType
from typing import Self

from claimvision.memory import ImageHandle


@dataclass(frozen=True, slots=True)
class ExtractedVideoFrame:
    """Own one normalized video frame and its presentation timestamp."""

    index: int
    timestamp_seconds: float
    image: ImageHandle

    @property
    def closed(self) -> bool:
        """Return whether this frame has released its image owner."""
        return self.image.closed

    def close(self) -> None:
        """Release the frame's RGB buffer exactly once."""
        self.image.close()

    def __enter__(self) -> Self:
        """Return this live owned frame for scoped use."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release the frame regardless of body success or failure."""
        self.close()
