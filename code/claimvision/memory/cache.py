"""Least-recently-used storage for inactive NumPy pool buffers."""

from __future__ import annotations

from collections import OrderedDict, defaultdict, deque

from claimvision.memory.lease import BufferArray


class BufferCache[SpecT]:
    """Own cached buffers and evict the least recently returned storage."""

    __slots__ = ("_by_spec", "_bytes", "_entries")

    def __init__(self) -> None:
        """Create an empty cache with no external references."""
        self._entries: OrderedDict[int, tuple[SpecT, BufferArray]] = OrderedDict()
        self._by_spec: dict[SpecT, deque[int]] = defaultdict(deque)
        self._bytes = 0

    @property
    def bytes(self) -> int:
        """Return the aggregate bytes retained by this cache."""
        return self._bytes

    @property
    def count(self) -> int:
        """Return the number of cached base arrays."""
        return len(self._entries)

    def take(self, spec: SpecT) -> BufferArray | None:
        """Remove and return the newest cached buffer matching a spec."""
        matching = self._by_spec.get(spec)
        if not matching:
            return None
        buffer_id = matching.pop()
        if not matching:
            del self._by_spec[spec]
        _, buffer = self._entries.pop(buffer_id)
        self._bytes -= int(buffer.nbytes)
        return buffer

    def put(self, spec: SpecT, buffer: BufferArray, max_bytes: int) -> bool:
        """Cache a buffer after evicting older entries to fit its bytes."""
        buffer_bytes = int(buffer.nbytes)
        if buffer_bytes > max_bytes:
            return False
        while self._entries and self._bytes + buffer_bytes > max_bytes:
            self._evict_oldest()
        buffer_id = id(buffer)
        self._entries[buffer_id] = (spec, buffer)
        self._by_spec[spec].append(buffer_id)
        self._bytes += buffer_bytes
        return True

    def clear(self) -> None:
        """Release every cached buffer reference."""
        self._entries.clear()
        self._by_spec.clear()
        self._bytes = 0

    def _evict_oldest(self) -> None:
        buffer_id, (spec, buffer) = self._entries.popitem(last=False)
        matching = self._by_spec[spec]
        matching.remove(buffer_id)
        if not matching:
            del self._by_spec[spec]
        self._bytes -= int(buffer.nbytes)
