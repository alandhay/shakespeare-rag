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

import json
import random
import time
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from scriptrag.config import AWSConfig, IndexConfig
from scriptrag.logging import get_logger, log_duration

if TYPE_CHECKING:  # pragma: no cover - typing only
    from mypy_boto3_bedrock_runtime.client import BedrockRuntimeClient

log = get_logger(__name__)

#: Bedrock error codes worth retrying. Anything else -- bad model id, denied
#: access, malformed body -- will fail identically on a retry, so failing fast
#: gives a usable error instead of the same one six backoffs later.
RETRYABLE_ERROR_CODES = frozenset(
    {
        "ThrottlingException",
        "TooManyRequestsException",
        "ServiceUnavailableException",
        "InternalServerException",
        "ModelNotReadyException",
        "ModelTimeoutException",
    }
)


class EmbeddingError(RuntimeError):
    """Raised when embedding fails in a way retrying will not fix."""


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
            import boto3

            session = boto3.Session(
                profile_name=self._aws.profile,
                region_name=self._aws.resolved_bedrock_region,
            )
            self._client = session.client("bedrock-runtime")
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
        from botocore.exceptions import BotoCoreError, ClientError

        body = json.dumps(
            {
                "texts": texts,
                "input_type": input_type,
                "truncate": self._config.embed_truncate,
            }
        )

        last_error: Exception | None = None
        for attempt in range(1, self._config.embed_max_retries + 1):
            try:
                with log_duration(
                    log,
                    "embed.invoke",
                    model=self.model_id,
                    n_texts=len(texts),
                    input_type=input_type,
                    attempt=attempt,
                ):
                    response = self.client.invoke_model(modelId=self.model_id, body=body)
                payload = json.loads(response["body"].read())
                return self._vectors_from(payload, expected=len(texts))

            except ClientError as exc:
                code = exc.response.get("Error", {}).get("Code", "")
                if code not in RETRYABLE_ERROR_CODES:
                    msg = f"Bedrock rejected the request ({code}): {exc}"
                    raise EmbeddingError(msg) from exc
                last_error = exc
                self._sleep_before_retry(attempt, code)

            except BotoCoreError as exc:
                # Connection-level problems are worth retrying; a bad endpoint
                # will simply exhaust the attempts and report itself.
                last_error = exc
                self._sleep_before_retry(attempt, type(exc).__name__)

        msg = (
            f"embedding failed after {self._config.embed_max_retries} attempts: {last_error}"
        )
        raise EmbeddingError(msg) from last_error

    def _sleep_before_retry(self, attempt: int, reason: str) -> None:
        """Exponential backoff with full jitter.

        Jitter is not decoration: without it, concurrent batches retry in
        lockstep and re-throttle each other on every round.
        """
        ceiling = min(
            self._config.embed_base_backoff_seconds * (2 ** (attempt - 1)),
            self._config.embed_max_backoff_seconds,
        )
        delay = random.uniform(0.0, ceiling)
        log.warning(
            "embed.retrying", attempt=attempt, reason=reason, sleep_seconds=round(delay, 3)
        )
        time.sleep(delay)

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
