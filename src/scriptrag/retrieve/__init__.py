"""Retrieval configurations, all behind one interface."""

from scriptrag.retrieve.base import (
    FILTER_KEYS,
    ChunkFilter,
    FilterError,
    Result,
    Retriever,
)
from scriptrag.retrieve.bm25 import BM25Retriever
from scriptrag.retrieve.dense import DenseRetriever
from scriptrag.retrieve.fusion import FusedChunk, reciprocal_rank_fusion
from scriptrag.retrieve.hybrid import HybridRetriever
from scriptrag.retrieve.registry import (
    ALL_CONFIGURATIONS,
    IMPLEMENTED,
    UnknownRetrieverError,
    available_retrievers,
    build_retrievers,
)

__all__ = [
    "ALL_CONFIGURATIONS",
    "FILTER_KEYS",
    "IMPLEMENTED",
    "BM25Retriever",
    "ChunkFilter",
    "DenseRetriever",
    "FilterError",
    "FusedChunk",
    "HybridRetriever",
    "Result",
    "Retriever",
    "UnknownRetrieverError",
    "available_retrievers",
    "build_retrievers",
    "reciprocal_rank_fusion",
]
