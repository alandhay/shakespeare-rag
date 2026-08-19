"""Constructing retrieval configurations by name.

One place that knows which configurations exist and how to build them, so the
CLI and the evaluation harness cannot drift apart about what "hybrid" means.

Configurations not yet implemented are named here anyway, and asking for one
says which step it arrives in. That is more useful than an unknown-name error,
which would leave the caller guessing whether they had made a typo.
"""

from __future__ import annotations

from collections.abc import Callable

from scriptrag.config import Config
from scriptrag.logging import get_logger
from scriptrag.retrieve.base import Retriever
from scriptrag.retrieve.bm25 import BM25Retriever
from scriptrag.retrieve.dense import DenseRetriever
from scriptrag.retrieve.hybrid import HybridRetriever
from scriptrag.retrieve.rerank import RerankedRetriever

log = get_logger(__name__)

#: Every configuration the project will compare, in the order they are built.
ALL_CONFIGURATIONS = ("bm25", "dense", "hybrid", "reranked")
#: What can be constructed today.
IMPLEMENTED = ("bm25", "dense", "hybrid", "reranked")
#: Nothing is unbuilt any more; kept so a future addition can be named here.
_ARRIVES_IN: dict[str, int] = {}
#: `reranked-<arm>` wraps that arm instead of the configured default, so a
#: comparison can separate "the reranker helped" from "the pool was better".
_RERANK_PREFIX = "reranked-"

_BUILDERS: dict[str, Callable[[Config], Retriever]] = {
    "bm25": BM25Retriever.from_config,
    "dense": DenseRetriever.from_config,
    "hybrid": HybridRetriever.from_config,
    "reranked": lambda config: RerankedRetriever.from_config(
        config,
        _BUILDERS[config.retrieval.rerank_wraps](config),
        name="reranked",
    ),
}


class UnknownRetrieverError(ValueError):
    """Raised for a configuration name that does not exist or is not built yet."""


def build_retrievers(config: Config, names: list[str] | None = None) -> dict[str, Retriever]:
    """Construct the named configurations, defaulting to everything implemented.

    Raises if a named configuration cannot be built. Asking for something
    specific and silently getting less would be worse than an error.
    """
    requested = list(names) if names else list(IMPLEMENTED)

    retrievers: dict[str, Retriever] = {}
    for name in requested:
        key = name.strip().lower()
        if (builder := _BUILDERS.get(key)) is not None:
            retrievers[key] = builder(config)
        elif key.startswith(_RERANK_PREFIX):
            arm = key.removeprefix(_RERANK_PREFIX)
            if (inner := _BUILDERS.get(arm)) is None or arm == "reranked":
                known = ", ".join(n for n in _BUILDERS if n != "reranked")
                msg = f"cannot rerank {arm!r}; wrappable configurations: {known}"
                raise UnknownRetrieverError(msg)
            retrievers[key] = RerankedRetriever.from_config(
                config, inner(config), name=key
            )
        elif (step := _ARRIVES_IN.get(key)) is not None:
            msg = f"retrieval configuration {key!r} is not built yet; it arrives in step {step}"
            raise UnknownRetrieverError(msg)
        else:
            known = ", ".join(ALL_CONFIGURATIONS)
            msg = f"unknown retrieval configuration {key!r}. Known: {known}"
            raise UnknownRetrieverError(msg)
    return retrievers


def available_retrievers(config: Config) -> tuple[dict[str, Retriever], dict[str, str]]:
    """Build every configuration whose index actually exists.

    Returns ``(built, skipped)``, where ``skipped`` maps a configuration name to
    why it could not be constructed -- most often that its index has not been
    built yet. Used when the caller did not name configurations explicitly:
    evaluating what is present is more useful than refusing to evaluate
    anything, but only if the omission is reported rather than hidden.
    """
    built: dict[str, Retriever] = {}
    skipped: dict[str, str] = {}
    for name in ALL_CONFIGURATIONS:
        builder = _BUILDERS[name]
        try:
            built[name] = builder(config)
        except (OSError, RuntimeError, ValueError) as exc:
            skipped[name] = str(exc)
            log.info("retrieve.unavailable", configuration=name, reason=str(exc))
    return built, skipped
