"""Building the indexes that retrieval reads: the chunk record, and BM25."""

from scriptrag.index.bm25 import BM25Index, IndexStaleError
from scriptrag.index.embed import BedrockCohereEmbedder, Embedder, EmbeddingError
from scriptrag.index.service import IndexService
from scriptrag.index.store import (
    ChunkStore,
    IndexMeta,
    IndexNotBuiltError,
    chunk_from_dict,
    chunk_to_dict,
    fingerprint_chunks,
)
from scriptrag.index.tokenize import normalise, tokenize
from scriptrag.index.vectorstore import (
    LanceDBVectorStore,
    VectorHit,
    VectorRecord,
    VectorStore,
    VectorStoreError,
)

__all__ = [
    "BM25Index",
    "BedrockCohereEmbedder",
    "ChunkStore",
    "Embedder",
    "EmbeddingError",
    "IndexMeta",
    "IndexNotBuiltError",
    "IndexService",
    "IndexStaleError",
    "LanceDBVectorStore",
    "VectorHit",
    "VectorRecord",
    "VectorStore",
    "VectorStoreError",
    "chunk_from_dict",
    "chunk_to_dict",
    "fingerprint_chunks",
    "normalise",
    "tokenize",
]
