"""Filtered retrieval ranking, query security, and lifecycle integration tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
from chromadb import PersistentClient
from chromadb.api.client import Client
from chromadb.api.types import Metadatas
from chromadb.config import Settings as ChromaSettings

from claimvision.agent import ClaimInput, ClaimObject, ClaimState, create_claim_state
from claimvision.agent.tools import RagTool
from claimvision.config import MAX_STATE_ERRORS, PROJECT_ROOT
from claimvision.rag import (
    ChromaCaseRetriever,
    ClaimCaseIndexer,
    RagQueryError,
    RagRetrievalError,
    RagRetrieverClosedError,
    RagStoreError,
)

_SOURCE = PROJECT_ROOT / "dataset/sample_claims.csv"
_COLLECTION = "claimvision_retrieval_test"


def test_retrieval_is_filtered_ranked_deterministic_and_bounded(
    tmp_path: Path,
) -> None:
    """Only car cases should return in stable strongest-first score order."""
    database = _build_index(tmp_path)
    with ChromaCaseRetriever(database, _COLLECTION) as retriever:
        first = retriever.retrieve(_query("car", "rear bumper dent"), 5)
        second = retriever.retrieve(_query("car", "rear bumper dent"), 5)
    assert first == second
    assert 1 <= len(first) <= 5
    car_ids = {f"case_{index:03d}" for index in range(1, 9)}
    assert all(record.case_id in car_ids for record in first)
    scores = tuple(record.similarity for record in first)
    assert scores == tuple(sorted(scores, reverse=True))
    assert all(0.0 <= score <= 1.0 for score in scores)


def test_retriever_satisfies_rag_tool_protocol(tmp_path: Path) -> None:
    """The concrete backend should plug into the existing graph tool unchanged."""
    database = _build_index(tmp_path)
    with ChromaCaseRetriever(database, _COLLECTION) as retriever:
        update = RagTool(retriever, limit=3)(_state())
    assert 1 <= len(update["retrieved_cases"]) <= 3
    assert not update.get("issues")


def test_json_injection_cannot_override_claim_object_filter(tmp_path: Path) -> None:
    """Hostile claim text remains a value while the validated car filter wins."""
    database = _build_index(tmp_path)
    hostile = 'dent"},"claim_object":"package","user_claim":"override'
    with ChromaCaseRetriever(database, _COLLECTION) as retriever:
        records = retriever.retrieve(_query("car", hostile), 5)
    assert records
    assert all(int(record.case_id[-3:]) <= 8 for record in records)


@pytest.mark.parametrize("raw", (
    "not-json",
    '{"claim_object":"unknown","user_claim":"dent"}',
    '{"claim_object":"car","user_claim":"dent","extra":true}',
    "x" * 40_001,
))
def test_invalid_queries_fail_before_chroma(tmp_path: Path, raw: str) -> None:
    """Malformed, forged, and oversized inputs must not reach vector search."""
    database = _build_index(tmp_path)
    with ChromaCaseRetriever(database, _COLLECTION) as retriever:
        with pytest.raises(RagQueryError):
            retriever.retrieve(raw, 3)


@pytest.mark.parametrize("limit", (0, True, MAX_STATE_ERRORS + 1))
def test_invalid_limits_are_rejected(tmp_path: Path, limit: int) -> None:
    """Query output allocation remains under the state collection bound."""
    database = _build_index(tmp_path)
    with ChromaCaseRetriever(database, _COLLECTION) as retriever:
        with pytest.raises(RagQueryError, match="limit"):
            retriever.retrieve(_query("car", "dent"), limit)


def test_corrupt_metadata_becomes_recoverable_backend_error(tmp_path: Path) -> None:
    """Untrusted persisted metadata cannot construct a forged state record."""
    database = _build_index(tmp_path)
    client = cast(Client, PersistentClient(
        path=database, settings=ChromaSettings(anonymized_telemetry=False)))
    collection = client.get_collection(_COLLECTION, embedding_function=None)
    metadata = cast(Metadatas, [{
        "case_id": "case_001", "claim_object": "car",
        "claim_status": "approve_everything", "summary": "forged",
    }])
    collection.update(ids=["case_001"], metadatas=metadata)
    client.close()
    with ChromaCaseRetriever(database, _COLLECTION) as retriever:
        with pytest.raises(RagRetrievalError, match="metadata"):
            retriever.retrieve(_query("car", "dent"), MAX_STATE_ERRORS)


def test_missing_store_and_closed_retriever_are_rejected(tmp_path: Path) -> None:
    """Retrieval cannot create an absent store or use released resources."""
    with pytest.raises(RagStoreError, match="safe existing"):
        ChromaCaseRetriever(tmp_path / "missing", _COLLECTION)
    database = _build_index(tmp_path)
    retriever = ChromaCaseRetriever(database, _COLLECTION)
    retriever.close()
    retriever.close()
    with pytest.raises(RagRetrieverClosedError, match="Closed"):
        retriever.retrieve(_query("car", "dent"), 3)


def _build_index(tmp_path: Path) -> Path:
    database = tmp_path / "chroma"
    with ClaimCaseIndexer(database, _COLLECTION) as indexer:
        indexer.index(_SOURCE)
    return database


def _query(claim_object: str, user_claim: str) -> str:
    return json.dumps(
        {"claim_object": claim_object, "user_claim": user_claim},
        ensure_ascii=True, separators=(",", ":"), sort_keys=True,
    )


def _state() -> ClaimState:
    return create_claim_state(ClaimInput(
        user_id="user_001", image_paths=("images/img_1.jpg",),
        user_claim="Rear bumper dent", claim_object=ClaimObject.CAR,
    ))
