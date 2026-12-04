"""Shared pytest fixtures: isolated temporary SQLite database per test."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def db_path(monkeypatch: pytest.MonkeyPatch) -> Path:
    tmp_dir = tempfile.mkdtemp(prefix="music-quote-test-")
    path = Path(tmp_dir) / "test.db"
    monkeypatch.setenv("MUSIC_DB_PATH", str(path))
    # Import after the env var is set so config picks up the test path.
    from app import config
    from app.solver import invalidate_region_cache, reset_cache_stats

    monkeypatch.setattr(config, "DEFAULT_DB_PATH", path)
    # The region cache is process-resident; isolate it per test.
    invalidate_region_cache()
    reset_cache_stats()
    yield path
    invalidate_region_cache()
    reset_cache_stats()


@pytest.fixture()
def client(db_path: Path) -> TestClient:
    from app.database import init_db
    from app.main import app

    init_db(str(db_path))
    # raise_server_exceptions keeps 204/4xx behaviour explicit.
    with TestClient(app, raise_server_exceptions=True) as c:
        yield c
