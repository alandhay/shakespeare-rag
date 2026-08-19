"""structlog configuration and a timing helper used across the pipeline."""

from __future__ import annotations

import logging
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, TextIO, cast

import structlog

from scriptrag.config import LoggingConfig

_configured = False


class _LateBoundStderr:
    """A file-like proxy that resolves ``sys.stderr`` at write time.

    Logging is configured exactly once per process, but ``sys.stderr`` can be
    replaced afterwards -- pytest's capture, typer's ``CliRunner``, or any
    caller redirecting output. Binding the stream object at configure time
    means every later write goes to a stream that is by then closed, which
    raises ``ValueError: I/O operation on closed file`` from inside the logger.
    Resolving the attribute on each write costs nothing and removes the whole
    class of problem.
    """

    def write(self, message: str) -> int:
        return sys.stderr.write(message)

    def flush(self) -> None:
        sys.stderr.flush()

    def isatty(self) -> bool:
        return sys.stderr.isatty()


def configure_logging(cfg: LoggingConfig) -> None:
    """Idempotently install the structlog pipeline.

    Safe to call from every CLI entry point; only the first call takes effect so
    that a library consumer's own configuration is not clobbered.
    """
    global _configured
    if _configured:
        return

    level = getattr(logging, cfg.level.upper(), logging.INFO)
    stream = _LateBoundStderr()
    # Catches anything logging through the stdlib -- botocore, in practice.
    logging.basicConfig(format="%(message)s", stream=stream, level=level)

    renderer: structlog.typing.Processor = (
        structlog.processors.JSONRenderer()
        if cfg.format == "json"
        else structlog.dev.ConsoleRenderer(colors=stream.isatty())
    )

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        # structlog's stub asks for TextIO; the proxy implements the three
        # methods it actually calls, which is all PrintLogger needs.
        logger_factory=structlog.PrintLoggerFactory(file=cast("TextIO", stream)),
        cache_logger_on_first_use=True,
    )
    _configured = True


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a bound logger. ``name`` is conventionally ``__name__``."""
    logger: structlog.stdlib.BoundLogger = structlog.get_logger(name)
    return logger


@contextmanager
def log_duration(
    logger: structlog.stdlib.BoundLogger, event: str, **fields: Any
) -> Iterator[dict[str, Any]]:
    """Time a block and emit one structured event with ``duration_ms``.

    Yields a mutable dict; anything put in it is merged into the final log line,
    which lets a caller record a result count it only knows at the end::

        with log_duration(log, "retrieve", retriever="bm25") as span:
            results = do_work()
            span["n_results"] = len(results)
    """
    extra: dict[str, Any] = {}
    start = time.perf_counter()
    try:
        yield extra
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        logger.error(
            event,
            duration_ms=round(elapsed_ms, 2),
            outcome="error",
            error=type(exc).__name__,
            **fields,
            **extra,
        )
        raise
    else:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        logger.info(
            event, duration_ms=round(elapsed_ms, 2), outcome="ok", **fields, **extra
        )
