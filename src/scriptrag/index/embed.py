"""Embedding text with Cohere Embed on Amazon Bedrock.

Everything here exists because embedding is the one operation in this system
that costs money and can fail halfway through. That shapes three decisions:

**Documents and queries are embedded differently.** Cohere v3 embeddings are
*asymmetric*: a document is embedded with ``search_document`` and a query with
``search_query``. Using one type for both is not a subtle degradation -- it is
the single most common way to make a dense retriever quietly mediocre, and
nothing anywhere reports it. The two paths are therefore separate methods, and
the input types come from config rather than from a literal at a call site.

**Throttling is expected, not exceptional.** Bedrock throttles on burst, so
retries use exponential backoff with jitter. Jitter matters: without it,
concurrent batches retry in lockstep and re-throttle each other.

**Batches are small and their results are handed back immediately.** The caller
persists after each batch, so a crash costs one batch rather than the corpus.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from scriptrag.bedrock import BedrockError, invoke_with_retry, make_runtime_client
from scriptrag.config import AWSConfig, IndexConfig
from scriptrag.logging import get_logger

if TYPE_CHECKING:  # pragma: no cover - typing only
    from mypy_boto3_bedrock_runtime.client import BedrockRuntimeClient

log = get_logger(__name__)


class EmbeddingError(BedrockError):
    """Raised when embedding fails in a way retrying will not fix.

    A subclass of :class:`~scriptrag.bedrock.BedrockError` so callers can catch
    either the general Bedrock failure or specifically an embedding one.
    """


@runtime_checkable
class Embedder(Protocol):
    """Anything that can turn text into vectors.

    A protocol so the indexing pipeline and the dense retriever can be tested
    without Bedrock, and so a different provider is a swap rather than a
    rewrite.
    """

    @property
    def model_id(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def batched(items: Sequence[str], size: int) -> Iterator[list[str]]:
    """Yield ``items`` in lists of at most ``size``."""
    if size <= 0:
        msg = f"batch size must be positive, got {size}"
        raise ValueError(msg)
    for start in range(0, len(items), size):
        yield list(items[start : start + size])


class BedrockCohereEmbedder:
    """Cohere Embed via ``bedrock-runtime.invoke_model``."""

    def __init__(self, index_config: IndexConfig, aws_config: AWSConfig) -> None:
        self._config = index_config
        self._aws = aws_config
        self._client: BedrockRuntimeClient | None = None
        #: Bumped per successful call, so the caller can report what was spent.
        self.calls = 0
        self.texts_embedded = 0

    @property
    def model_id(self) -> str:
        return self._config.embed_model_id

    @property
    def dimensions(self) -> int:
        return self._config.embed_dimensions

    @property
    def client(self) -> BedrockRuntimeClient:
        """Created lazily, so importing this module never touches AWS."""
        if self._client is None:
            self._client = make_runtime_client(self._aws)
        return self._client

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed chunk texts. Batched to the model's per-call limit."""
        if not texts:
            return []
        vectors: list[list[float]] = []
        for batch in batched(texts, self._config.embed_batch_size):
            vectors.extend(self._invoke(batch, self._config.embed_input_type_document))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed one query. Uses the *query* input type -- see the module docstring."""
        return self._invoke([text], self._config.embed_input_type_query)[0]

    def _invoke(self, texts: list[str], input_type: str) -> list[list[float]]:
        try:
            payload = invoke_with_retry(
                self.client,
                model_id=self.model_id,
                body={
                    "texts": texts,
                    "input_type": input_type,
                    "truncate": self._config.embed_truncate,
                },
                max_retries=self._config.embed_max_retries,
                base_backoff_seconds=self._config.embed_base_backoff_seconds,
                max_backoff_seconds=self._config.embed_max_backoff_seconds,
                event="embed.invoke",
                n_texts=len(texts),
                input_type=input_type,
            )
        except BedrockError as exc:
            raise EmbeddingError(str(exc)) from exc
        return self._vectors_from(payload, expected=len(texts))

    def _vectors_from(self, payload: dict[str, Any], *, expected: int) -> list[list[float]]:
        raw = payload.get("embeddings")
        # Cohere v4 returns {"embeddings": {"float": [...]}}; v3 returns a list.
        if isinstance(raw, dict):
            raw = raw.get("float") or next(iter(raw.values()), None)
        if not isinstance(raw, list):
            msg = f"unexpected embedding response shape: keys={sorted(payload)}"
            raise EmbeddingError(msg)

        if len(raw) != expected:
            # Silently accepting a short response would misalign every vector
            # after it with the wrong chunk.
            msg = f"asked for {expected} embeddings, got {len(raw)}"
            raise EmbeddingError(msg)

        vectors = [[float(value) for value in vector] for vector in raw]
        for vector in vectors:
            if len(vector) != self.dimensions:
                msg = (
                    f"model returned {len(vector)}-dimensional vectors but config says "
                    f"{self.dimensions}; set SCRIPTRAG_INDEX__EMBED_DIMENSIONS to match"
                )
                raise EmbeddingError(msg)

        self.calls += 1
        self.texts_embedded += len(vectors)
        return vectors
