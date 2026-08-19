"""Shared Bedrock plumbing: client construction and the retry policy.

Two call sites need this -- embedding at index time and reranking at query
time -- and the retry behaviour is subtle enough that having two copies would
mean fixing throttling bugs twice. What lives here is only the mechanics; what
each model expects in its request body stays with that model's client.

The retry policy has two halves worth stating:

**Only some failures are worth retrying.** Throttling and transient server
errors will pass; a bad model id, a malformed body or denied access will fail
identically six backoffs later, so those are raised immediately with the
original error attached. A wrong-credentials message after forty seconds of
silent retrying is a much worse diagnostic than the same message at once.

**Backoff uses full jitter.** ``random.uniform(0, ceiling)`` rather than the
ceiling itself. Without it, concurrent batches that were throttled together
retry together and re-throttle each other on every round.
"""

from __future__ import annotations

import json
import random
import time
from typing import TYPE_CHECKING, Any

from scriptrag.config import AWSConfig
from scriptrag.logging import get_logger, log_duration

if TYPE_CHECKING:  # pragma: no cover - typing only
    from mypy_boto3_bedrock_runtime.client import BedrockRuntimeClient

log = get_logger(__name__)

#: Bedrock error codes worth retrying. Anything else fails fast.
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


class BedrockError(RuntimeError):
    """Raised when a Bedrock call fails in a way retrying will not fix."""


def make_runtime_client(aws: AWSConfig) -> BedrockRuntimeClient:
    """Construct a ``bedrock-runtime`` client.

    Imported inside the function so that importing any module that *might*
    call Bedrock never touches AWS -- which is what lets the whole test suite
    run with no credentials and no network.
    """
    import boto3

    session = boto3.Session(
        profile_name=aws.profile, region_name=aws.resolved_bedrock_region
    )
    return session.client("bedrock-runtime")


def invoke_with_retry(
    client: Any,
    *,
    model_id: str,
    body: dict[str, Any],
    max_retries: int,
    base_backoff_seconds: float,
    max_backoff_seconds: float,
    event: str,
    **log_fields: Any,
) -> dict[str, Any]:
    """Call ``invoke_model`` and return the decoded response body.

    Raises :class:`BedrockError` on a non-retryable failure, or once the retry
    budget is exhausted.
    """
    from botocore.exceptions import BotoCoreError, ClientError

    payload = json.dumps(body)
    last_error: Exception | None = None

    for attempt in range(1, max(1, max_retries) + 1):
        try:
            with log_duration(log, event, model=model_id, attempt=attempt, **log_fields):
                response = client.invoke_model(modelId=model_id, body=payload)
            decoded: dict[str, Any] = json.loads(response["body"].read())
            return decoded

        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code not in RETRYABLE_ERROR_CODES:
                msg = f"Bedrock rejected the request ({code}): {exc}"
                raise BedrockError(msg) from exc
            last_error = exc
            _sleep_before_retry(
                attempt, code, base_backoff_seconds, max_backoff_seconds
            )

        except BotoCoreError as exc:
            # Connection-level problems are worth retrying; a genuinely bad
            # endpoint simply exhausts the attempts and reports itself.
            last_error = exc
            _sleep_before_retry(
                attempt, type(exc).__name__, base_backoff_seconds, max_backoff_seconds
            )

    msg = f"{event} failed after {max_retries} attempts: {last_error}"
    raise BedrockError(msg) from last_error


def _sleep_before_retry(
    attempt: int, reason: str, base_seconds: float, max_seconds: float
) -> None:
    """Exponential backoff with full jitter. See the module docstring."""
    ceiling = min(base_seconds * (2 ** (attempt - 1)), max_seconds)
    delay = random.uniform(0.0, ceiling)
    log.warning(
        "bedrock.retrying", attempt=attempt, reason=reason, sleep_seconds=round(delay, 3)
    )
    time.sleep(delay)
