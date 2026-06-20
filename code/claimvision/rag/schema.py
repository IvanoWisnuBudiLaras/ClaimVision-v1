"""Shared immutable Chroma collection identity and compatibility checks."""

from __future__ import annotations

import re
from types import MappingProxyType
from typing import Final

from chromadb.api.models.Collection import Collection

from claimvision.config import RAG_EMBEDDING_DIMENSIONS, RAG_SCHEMA_VERSION
from claimvision.rag.errors import RagStoreError

COLLECTION_NAME_PATTERN: Final = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9._-]{2,127}"
)
COLLECTION_METADATA: Final = MappingProxyType({
    "claimvision_schema": RAG_SCHEMA_VERSION,
    "embedding_algorithm": "signed_blake2b_feature_hash_v1",
    "embedding_dimensions": RAG_EMBEDDING_DIMENSIONS,
    "hnsw:space": "cosine",
})


def validate_collection_name(name: str) -> None:
    """Reject collection identifiers outside Chroma's safe portable subset."""
    if not isinstance(name, str) or COLLECTION_NAME_PATTERN.fullmatch(name) is None:
        raise ValueError("Chroma collection name is invalid")


def validate_collection_schema(collection: Collection) -> None:
    """Require exact embedding identity before indexing or retrieval."""
    metadata = collection.metadata or {}
    if any(metadata.get(key) != value
           for key, value in COLLECTION_METADATA.items()):
        raise RagStoreError("Chroma collection schema is incompatible")
