"""Retrieval and indexing for labeled claim examples."""

from claimvision.rag.case_loader import SAMPLE_COLUMNS, load_sample_cases
from claimvision.rag.embedding import LocalHashEmbedding
from claimvision.rag.errors import (
    RagDatasetError,
    RagIndexerClosedError,
    RagIndexError,
    RagQueryError,
    RagRetrievalError,
    RagRetrieverClosedError,
    RagStoreError,
)
from claimvision.rag.indexer import ClaimCaseIndexer
from claimvision.rag.models import IndexReport, RetrievalQuery, SampleClaimCase
from claimvision.rag.retriever import ChromaCaseRetriever

__all__ = [
    "ClaimCaseIndexer",
    "ChromaCaseRetriever",
    "IndexReport",
    "LocalHashEmbedding",
    "RagDatasetError",
    "RagIndexError",
    "RagIndexerClosedError",
    "RagQueryError",
    "RagRetrievalError",
    "RagRetrieverClosedError",
    "RagStoreError",
    "RetrievalQuery",
    "SAMPLE_COLUMNS",
    "SampleClaimCase",
    "load_sample_cases",
]
