"""Chroma case index idempotency, integrity, privacy, and lifecycle tests."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
from chromadb import PersistentClient
from chromadb.api.client import Client
from chromadb.api.models.Collection import Collection
from chromadb.api.types import PyEmbeddings
from chromadb.config import Settings as ChromaSettings

from claimvision.config import (
    DEFAULT_WEB_RESPONSE_LIMIT_BYTES,
    PROJECT_ROOT,
    RAG_EMBEDDING_DIMENSIONS,
)
from claimvision.rag import (
    ClaimCaseIndexer,
    RagDatasetError,
    RagIndexerClosedError,
    RagStoreError,
    load_sample_cases,
)

_SOURCE = PROJECT_ROOT / "dataset/sample_claims.csv"
_COLLECTION = "claimvision_test_cases"


def test_sample_loader_and_index_exactly_cover_labeled_cases(tmp_path: Path) -> None:
    """All 20 validated examples should be indexed without private identifiers."""
    cases = tuple(load_sample_cases(_SOURCE))
    assert len(cases) == len({case.case_id for case in cases}) == 20
    database = tmp_path / "chroma"
    with ClaimCaseIndexer(database, _COLLECTION) as indexer:
        report = indexer.index(_SOURCE)
    assert report.source_cases == report.indexed_cases == report.collection_cases == 20
    client, collection = _open_collection(database)
    result = collection.get(include=["documents", "metadatas"])
    serialized = repr((result["documents"], result["metadatas"]))
    assert collection.count() == 20
    assert "user_001" not in serialized
    assert "images/sample" not in serialized
    assert all(metadata and "summary" in metadata
               for metadata in result["metadatas"] or [])
    client.close()


def test_repeated_index_is_idempotent_and_removes_stale_ids(tmp_path: Path) -> None:
    """Rebuilds should update exact IDs and delete records absent from the source."""
    database = tmp_path / "chroma"
    with ClaimCaseIndexer(database, _COLLECTION) as indexer:
        first = indexer.index(_SOURCE)
        second = indexer.index(_SOURCE)
    assert first.source_sha256 == second.source_sha256
    assert second.deleted_stale_cases == 0
    client, collection = _open_collection(database)
    collection.upsert(
        ids=["stale_case"],
        embeddings=cast(PyEmbeddings, [
            [1.0, *([0.0] * (RAG_EMBEDDING_DIMENSIONS - 1))]
        ]),
        documents=["stale"], metadatas=[{"summary": "stale"}],
    )
    client.close()
    with ClaimCaseIndexer(database, _COLLECTION) as indexer:
        report = indexer.index(_SOURCE)
    assert report.deleted_stale_cases == 1
    assert report.collection_cases == 20


def test_malformed_source_is_rejected_before_any_upsert(tmp_path: Path) -> None:
    """Invalid headers must leave a newly created collection empty."""
    source = tmp_path / "bad.csv"
    source.write_text("wrong,columns\nvalue,value\n", encoding="utf-8")
    database = tmp_path / "chroma"
    with ClaimCaseIndexer(database, _COLLECTION) as indexer:
        with pytest.raises(RagDatasetError, match="file contract"):
            indexer.index(source)
    client, collection = _open_collection(database)
    assert collection.count() == 0
    client.close()


def test_oversized_source_is_rejected_before_hashing_or_parsing(tmp_path: Path) -> None:
    """The source fingerprint pass must honor the same hard size boundary."""
    source = tmp_path / "oversized.csv"
    with source.open("wb") as stream:
        stream.truncate(DEFAULT_WEB_RESPONSE_LIMIT_BYTES + 1)
    with ClaimCaseIndexer(tmp_path / "chroma", _COLLECTION) as indexer:
        with pytest.raises(RagDatasetError, match="file contract"):
            indexer.index(source)


def test_incompatible_collection_schema_is_rejected(tmp_path: Path) -> None:
    """An existing collection cannot silently change embedding dimensions."""
    database = tmp_path / "chroma"
    client = cast(Client, PersistentClient(
        path=database, settings=ChromaSettings(anonymized_telemetry=False)))
    client.create_collection(
        _COLLECTION, metadata={"claimvision_schema": 999},
        embedding_function=None,
    )
    client.close()
    with pytest.raises(RagStoreError, match="incompatible"):
        ClaimCaseIndexer(database, _COLLECTION)


def test_symlink_database_and_closed_indexer_are_rejected(tmp_path: Path) -> None:
    """Persistence cannot redirect through a symlink or reuse released resources."""
    target = tmp_path / "target"
    target.mkdir()
    link = tmp_path / "linked"
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(RagStoreError, match="safe directory"):
        ClaimCaseIndexer(link, _COLLECTION)
    indexer = ClaimCaseIndexer(tmp_path / "valid", _COLLECTION)
    indexer.close()
    indexer.close()
    with pytest.raises(RagIndexerClosedError, match="Closed"):
        indexer.index(_SOURCE)


def _open_collection(database: Path) -> tuple[Client, Collection]:
    client = cast(Client, PersistentClient(
        path=database, settings=ChromaSettings(anonymized_telemetry=False)))
    return client, client.get_collection(_COLLECTION, embedding_function=None)
