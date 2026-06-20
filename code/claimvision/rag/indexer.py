"""Idempotent bounded synchronization of labeled claims into local ChromaDB."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from types import TracebackType
from typing import Self, cast

from chromadb import PersistentClient
from chromadb.api.client import Client
from chromadb.api.types import Metadata, PyEmbeddings
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import ChromaError

from claimvision.config import (
    DEFAULT_WEB_RESPONSE_LIMIT_BYTES,
    FILE_SIGNATURE_READ_BYTES,
    RAG_INDEX_BATCH_SIZE,
)
from claimvision.rag.case_loader import load_sample_cases
from claimvision.rag.embedding import LocalHashEmbedding
from claimvision.rag.errors import (
    RagDatasetError,
    RagIndexerClosedError,
    RagStoreError,
)
from claimvision.rag.models import IndexReport, SampleClaimCase
from claimvision.rag.schema import (
    COLLECTION_METADATA,
    validate_collection_name,
    validate_collection_schema,
)


class ClaimCaseIndexer:
    """Own one Chroma client and synchronize a labeled sample collection."""

    __slots__ = ("_client", "_closed", "_collection", "_embedding")

    def __init__(self, database_path: Path, collection_name: str) -> None:
        """Create a telemetry-disabled persistent client in a safe directory."""
        path = _prepare_database_path(database_path)
        validate_collection_name(collection_name)
        self._embedding = LocalHashEmbedding()
        self._closed = False
        try:
            self._client = cast(Client, PersistentClient(
                path=path,
                settings=ChromaSettings(anonymized_telemetry=False),
            ))
            self._collection = self._client.get_or_create_collection(
                name=collection_name, metadata=dict(COLLECTION_METADATA),
                embedding_function=None,
            )
            validate_collection_schema(self._collection)
        except RagStoreError:
            self._client.close()
            raise
        except (ChromaError, OSError, ValueError) as error:
            client = getattr(self, "_client", None)
            if client is not None:
                client.close()
            raise RagStoreError("Chroma collection could not be initialized") from error

    def index(self, source_path: Path) -> IndexReport:
        """Validate all rows, upsert exact cases, and remove stale case IDs."""
        if self._closed:
            raise RagIndexerClosedError("Closed indexer cannot index cases")
        fingerprint = _source_sha256(source_path)
        cases = tuple(load_sample_cases(source_path))
        if not cases:
            raise RagDatasetError("Sample claims CSV contains no cases")
        ids = tuple(case.case_id for case in cases)
        if len(set(ids)) != len(ids):
            raise RagDatasetError("Sample claims contain duplicate case IDs")
        try:
            stale = self._existing_ids() - set(ids)
            for offset in range(0, len(cases), RAG_INDEX_BATCH_SIZE):
                self._upsert_batch(cases[offset:offset + RAG_INDEX_BATCH_SIZE],
                                   fingerprint)
            if stale:
                self._collection.delete(ids=sorted(stale))
            count = self._collection.count()
        except (ChromaError, OSError, ValueError) as error:
            raise RagStoreError("Chroma case synchronization failed") from error
        return IndexReport(len(cases), len(cases), len(stale), count, fingerprint)

    def _existing_ids(self) -> set[str]:
        result = self._collection.get(include=[])
        return set(result["ids"])

    def _upsert_batch(
        self, cases: tuple[SampleClaimCase, ...], fingerprint: str,
    ) -> None:
        documents = tuple(case.document() for case in cases)
        embeddings = self._embedding.embed(documents)
        metadatas = [_metadata(case, fingerprint) for case in cases]
        self._collection.upsert(
            ids=[case.case_id for case in cases],
            embeddings=cast(PyEmbeddings, embeddings), documents=list(documents),
            metadatas=metadatas,
        )

    def close(self) -> None:
        """Release Chroma process resources exactly once."""
        if self._closed:
            return
        self._closed = True
        self._client.close()

    def __enter__(self) -> Self:
        """Return the open owned indexer."""
        if self._closed:
            raise RagIndexerClosedError("Closed indexer cannot be re-entered")
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release Chroma regardless of index success."""
        self.close()


def _metadata(case: SampleClaimCase, fingerprint: str) -> Metadata:
    return {
        "case_id": case.case_id,
        "claim_object": case.claim_object.value,
        "claim_status": case.claim_status.value,
        "issue_type": case.issue_type.value,
        "object_part": case.object_part.value,
        "risk_flags": ";".join(flag.value for flag in case.risk_flags),
        "severity": case.severity.value,
        "summary": case.retrieval_summary(),
        "source_sha256": fingerprint,
    }


def _source_sha256(path: Path) -> str:
    digest = sha256()
    try:
        size = path.stat().st_size
        if not path.is_file() or size > DEFAULT_WEB_RESPONSE_LIMIT_BYTES:
            raise RagDatasetError("Sample claims source violates its file contract")
        with path.open("rb") as stream:
            while chunk := stream.read(FILE_SIGNATURE_READ_BYTES):
                digest.update(chunk)
    except RagDatasetError:
        raise
    except OSError as error:
        raise RagDatasetError("Sample claims source is unavailable") from error
    return digest.hexdigest()


def _prepare_database_path(path: Path) -> Path:
    if path.exists() and (path.is_symlink() or not path.is_dir()):
        raise RagStoreError("Chroma database path is not a safe directory")
    try:
        path.mkdir(parents=True, exist_ok=True)
        return path.resolve(strict=True)
    except OSError as error:
        raise RagStoreError("Chroma database directory could not be created") from error
