"""Shared fixtures.

Note the ``_isolate_env`` autouse fixture: ``Config`` reads a ``.env`` file, and
``get_config`` is cached. Without this, a developer's real ``.env`` would leak
into the test suite and results would differ between machines.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from scriptrag.config import (
    CacheConfig,
    Config,
    IngestConfig,
    SourceConfig,
    get_config,
)
from scriptrag.models import Chunk

FIXTURE_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    for name in [n for n in os.environ if n.startswith("SCRIPTRAG_")]:
        monkeypatch.delenv(name, raising=False)
    # Point the .env lookup at an empty directory so no real file is read.
    monkeypatch.chdir(tmp_path)
    get_config.cache_clear()
    yield
    get_config.cache_clear()


@pytest.fixture
def corpus_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "corpus"
    directory.mkdir()
    return directory


@pytest.fixture
def config(corpus_dir: Path, tmp_path: Path) -> Config:
    """A config wired entirely to temp directories."""
    return Config(
        source=SourceConfig(kind="local", local_dir=corpus_dir),
        cache=CacheConfig(dir=tmp_path / "cache"),
        ingest=IngestConfig(min_chars=10, min_work_chars=10),
    )


def write_script(directory: Path, name: str, body: str) -> Path:
    path = directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return path


def make_chunk(
    chunk_id: str,
    text: str,
    *,
    play: str = "THE TRAGEDY OF HAMLET, PRINCE OF DENMARK",
    act: str | None = "ACT I",
    scene: str | None = "SCENE I",
    speaker: str | None = None,
    characters_present: tuple[str, ...] = (),
    work_kind: str = "play",
    kind: str = "scene",
) -> Chunk:
    """A chunk with sensible defaults, for index and retrieval tests."""
    return Chunk(
        chunk_id=chunk_id,
        doc_id="doc-1",
        play=play,
        work_kind=work_kind,
        kind=kind,
        text=text,
        char_start=0,
        char_end=len(text),
        act=act,
        scene=scene,
        location="Elsinore",
        characters_present=characters_present,
        speaker=speaker,
        token_estimate=max(1, len(text) // 4),
    )
