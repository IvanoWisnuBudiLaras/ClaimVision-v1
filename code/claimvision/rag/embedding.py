"""Deterministic bounded local feature hashing for claim retrieval."""

from __future__ import annotations

import re
from dataclasses import dataclass
from hashlib import blake2b
from math import sqrt
from typing import Final

from claimvision.config import (
    MAX_RAG_DOCUMENT_CHARS,
    MAX_RAG_FEATURES,
    RAG_EMBEDDING_DIMENSIONS,
    RAG_INDEX_BATCH_SIZE,
)

_TOKEN_PATTERN: Final = re.compile(r"[^\W_]+", re.UNICODE)
_HASH_PERSON: Final = b"ClaimVisionRAG"


@dataclass(frozen=True, slots=True)
class LocalHashEmbedding:
    """Create normalized signed word and character n-gram embeddings."""

    dimensions: int = RAG_EMBEDDING_DIMENSIONS

    def __post_init__(self) -> None:
        """Require enough dimensions for useful collision distribution."""
        if type(self.dimensions) is not int or not 64 <= self.dimensions <= 4_096:
            raise ValueError("Embedding dimensions are outside the supported range")

    def embed(self, documents: tuple[str, ...]) -> list[list[float]]:
        """Embed one bounded batch without retaining source documents."""
        if not 1 <= len(documents) <= RAG_INDEX_BATCH_SIZE:
            raise ValueError("Embedding batch size is outside its limit")
        return [self.embed_one(document) for document in documents]

    def embed_one(self, document: str) -> list[float]:
        """Embed one non-empty bounded document into a unit-length vector."""
        if (
            not isinstance(document, str) or not document.strip()
            or len(document) > MAX_RAG_DOCUMENT_CHARS or "\x00" in document
        ):
            raise ValueError("Embedding document violates its text contract")
        vector = [0.0] * self.dimensions
        feature_count = 0
        previous = ""
        for token in _TOKEN_PATTERN.findall(document.casefold()):
            feature_count = self._add(vector, f"w:{token}", feature_count)
            if previous:
                feature_count = self._add(
                    vector, f"b:{previous}:{token}", feature_count)
            for index in range(max(1, len(token) - 2)):
                feature_count = self._add(
                    vector, f"c:{token[index:index + 3]}", feature_count)
            previous = token
        if feature_count == 0:
            feature_count = self._add(vector, f"raw:{document.casefold()}", 0)
        norm = sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            vector[0], norm = 1.0, 1.0
        return [value / norm for value in vector]

    def _add(
        self, vector: list[float], feature: str, feature_count: int,
    ) -> int:
        if feature_count >= MAX_RAG_FEATURES:
            return feature_count
        digest = blake2b(
            feature.encode("utf-8"), digest_size=8, person=_HASH_PERSON,
        ).digest()
        value = int.from_bytes(digest, "big")
        index = value % self.dimensions
        vector[index] += -1.0 if value & (1 << 63) else 1.0
        return feature_count + 1
