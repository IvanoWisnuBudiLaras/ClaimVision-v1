"""Determinism, locality, bounds, and normalization tests for RAG embeddings."""

from __future__ import annotations

from math import isclose, sqrt

import pytest

from claimvision.config import (
    MAX_RAG_DOCUMENT_CHARS,
    RAG_EMBEDDING_DIMENSIONS,
    RAG_INDEX_BATCH_SIZE,
)
from claimvision.rag import LocalHashEmbedding


def test_embedding_is_deterministic_normalized_and_fixed_width() -> None:
    """Identical text must map to the same finite unit vector every run."""
    embedding = LocalHashEmbedding()
    first = embedding.embed_one("Rear bumper dent damage")
    second = embedding.embed_one("Rear bumper dent damage")
    norm = sqrt(sum(value * value for value in first))
    assert first == second
    assert len(first) == RAG_EMBEDDING_DIMENSIONS
    assert isclose(norm, 1.0, rel_tol=1e-6)


def test_related_damage_text_is_closer_than_unrelated_text() -> None:
    """Word and character features should preserve basic claim locality."""
    embedding = LocalHashEmbedding()
    dent, related, unrelated = embedding.embed((
        "car rear bumper dent damage",
        "damage dent on rear car bumper",
        "laptop keyboard water spill stain",
    ))
    assert _cosine(dent, related) > _cosine(dent, unrelated)


@pytest.mark.parametrize("document", ("", "\x00", "x" * 40_001))
def test_invalid_documents_are_rejected(document: str) -> None:
    """Empty, control-rich, and oversized documents cannot amplify indexing."""
    with pytest.raises(ValueError, match="text contract"):
        LocalHashEmbedding().embed_one(document)


def test_embedding_batch_and_dimension_limits_are_enforced() -> None:
    """Output allocation and collision space must remain explicitly bounded."""
    with pytest.raises(ValueError, match="batch size"):
        LocalHashEmbedding().embed(tuple("x" for _ in range(
            RAG_INDEX_BATCH_SIZE + 1)))
    with pytest.raises(ValueError, match="dimensions"):
        LocalHashEmbedding(32)
    assert MAX_RAG_DOCUMENT_CHARS == 40_000


def _cosine(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))
