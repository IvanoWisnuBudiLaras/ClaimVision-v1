"""Owned filtered semantic retrieval over the validated local Chroma index."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from pathlib import Path
from types import TracebackType
from typing import Self, cast

from chromadb import PersistentClient
from chromadb.api.client import Client
from chromadb.api.types import Metadata, PyEmbeddings, QueryResult, Where
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import ChromaError
from pydantic import ValidationError

from claimvision.agent.enums import ClaimStatus
from claimvision.agent.retrieval_records import RetrievedCaseRecord
from claimvision.config import MAX_RAG_DOCUMENT_CHARS, MAX_STATE_ERRORS
from claimvision.rag.embedding import LocalHashEmbedding
from claimvision.rag.errors import (
    RagQueryError,
    RagRetrievalError,
    RagRetrieverClosedError,
    RagStoreError,
)
from claimvision.rag.models import RetrievalQuery
from claimvision.rag.schema import (
    validate_collection_name,
    validate_collection_schema,
)


class ChromaCaseRetriever:
    """Own one telemetry-disabled client and return bounded typed case matches."""

    __slots__ = ("_client", "_closed", "_collection", "_embedding")

    def __init__(self, database_path: Path, collection_name: str) -> None:
        """Open an existing compatible collection without creating new state."""
        path = _existing_database_path(database_path)
        validate_collection_name(collection_name)
        self._embedding = LocalHashEmbedding()
        self._closed = False
        try:
            self._client = cast(Client, PersistentClient(
                path=path, settings=ChromaSettings(anonymized_telemetry=False)))
            self._collection = self._client.get_collection(
                collection_name, embedding_function=None)
            validate_collection_schema(self._collection)
        except RagStoreError:
            self._client.close()
            raise
        except (ChromaError, OSError, ValueError) as error:
            client = getattr(self, "_client", None)
            if client is not None:
                client.close()
            raise RagStoreError("Chroma retrieval collection is unavailable") from error

    def retrieve(
        self, query: str, limit: int,
    ) -> tuple[RetrievedCaseRecord, ...]:
        """Return strongest same-object cases for one strict serialized query."""
        if self._closed:
            raise RagRetrieverClosedError("Closed retriever cannot query cases")
        parsed = _parse_query(query)
        if type(limit) is not int or not 1 <= limit <= MAX_STATE_ERRORS:
            raise RagQueryError("Retrieval limit is outside its supported range")
        vector = self._embedding.embed_one(query)
        where = cast(Where, {"claim_object": {"$eq": parsed.claim_object.value}})
        try:
            result = self._collection.query(
                query_embeddings=cast(PyEmbeddings, [vector]),
                n_results=limit, where=where,
                include=["metadatas", "distances"],
            )
            return _parse_result(result, parsed, limit)
        except RagRetrievalError:
            raise
        except (ChromaError, OSError, ValueError) as error:
            raise RagRetrievalError("Chroma case retrieval failed") from error

    def close(self) -> None:
        """Release Chroma process resources exactly once."""
        if self._closed:
            return
        self._closed = True
        self._client.close()

    def __enter__(self) -> Self:
        """Return the open owned retriever."""
        if self._closed:
            raise RagRetrieverClosedError("Closed retriever cannot be re-entered")
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release Chroma regardless of retrieval success."""
        self.close()


def _parse_query(raw: str) -> RetrievalQuery:
    if not isinstance(raw, str) or not raw or len(raw) > MAX_RAG_DOCUMENT_CHARS:
        raise RagQueryError("Retrieval query size or type is invalid")
    try:
        return RetrievalQuery.model_validate_json(raw, strict=True)
    except ValidationError as error:
        raise RagQueryError("Retrieval query violates its JSON schema") from error


def _parse_result(
    result: QueryResult, query: RetrievalQuery, limit: int,
) -> tuple[RetrievedCaseRecord, ...]:
    ids, metadatas, distances = (
        result.get("ids"), result.get("metadatas"), result.get("distances"))
    if not _single_result(ids, metadatas, distances):
        raise RagRetrievalError("Chroma result shape is invalid")
    row_ids = ids[0]
    row_metadata = cast(list[list[Metadata]], metadatas)[0]
    row_distances = cast(list[list[float]], distances)[0]
    if not len(row_ids) == len(row_metadata) == len(row_distances):
        raise RagRetrievalError("Chroma result fields have inconsistent lengths")
    if len(row_ids) > limit:
        raise RagRetrievalError("Chroma result exceeds the requested limit")
    records = tuple(
        _record(case_id, metadata, distance, query)
        for case_id, metadata, distance in zip(
            row_ids, row_metadata, row_distances, strict=True)
    )
    if len({record.case_id for record in records}) != len(records):
        raise RagRetrievalError("Chroma returned duplicate case IDs")
    return tuple(sorted(records, key=lambda item: (-item.similarity, item.case_id)))


def _record(
    case_id: str, metadata: Metadata | None, distance: float,
    query: RetrievalQuery,
) -> RetrievedCaseRecord:
    if (
        not isinstance(case_id, str) or not isinstance(metadata, Mapping)
        or isinstance(distance, bool)
        or not isinstance(distance, int | float) or not isfinite(distance)
        or metadata.get("case_id") != case_id
        or metadata.get("claim_object") != query.claim_object.value
    ):
        raise RagRetrievalError("Chroma case metadata is invalid")
    try:
        raw_decision, summary = metadata.get("claim_status"), metadata.get("summary")
        if not isinstance(raw_decision, str) or not isinstance(summary, str):
            raise ValueError("Decision metadata is not text")
        decision = ClaimStatus(raw_decision)
        similarity = max(0.0, min(1.0, 1.0 - float(distance)))
        return RetrievedCaseRecord(case_id, similarity, decision, summary)
    except (KeyError, TypeError, ValueError) as error:
        raise RagRetrievalError("Chroma case metadata is invalid") from error


def _single_result(*values: object) -> bool:
    return all(
        isinstance(value, list) and len(value) == 1
        and isinstance(value[0], list)
        for value in values
    )


def _existing_database_path(path: Path) -> Path:
    if path.is_symlink() or not path.is_dir():
        raise RagStoreError("Chroma database path is not a safe existing directory")
    try:
        return path.resolve(strict=True)
    except OSError as error:
        raise RagStoreError("Chroma database directory is unavailable") from error
