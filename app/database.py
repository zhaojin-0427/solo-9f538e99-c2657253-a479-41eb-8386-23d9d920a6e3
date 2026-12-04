"""SQLite persistence layer.

Two tables model one piece of music as used in the final cut:

* ``segments``     -- at most 18 music segments (段号 + 起止毫秒),
                      each segment can only be muted as a whole.
* ``must_listens`` -- director-marked periods that must stay audible.

SQLite is opened in WAL mode so that the director can keep appending
must-listen periods while the producer's quotation query is running.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterator

from . import config

_SCHEMA = """
CREATE TABLE IF NOT EXISTS segments (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    seg_index  INTEGER NOT NULL UNIQUE,
    start_ms   INTEGER NOT NULL,
    end_ms     INTEGER NOT NULL,
    CHECK (start_ms >= 0 AND end_ms > start_ms)
);

CREATE TABLE IF NOT EXISTS must_listens (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    start_ms   INTEGER NOT NULL,
    end_ms     INTEGER NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    CHECK (start_ms >= 0 AND end_ms > start_ms)
);
"""


def connect(db_path: str | None = None) -> sqlite3.Connection:
    """Open a connection with sane concurrency settings."""
    path = str(db_path or config.DEFAULT_DB_PATH)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


def init_db(db_path: str | None = None) -> None:
    """Create tables if they do not exist yet."""
    conn = connect(db_path)
    try:
        conn.executescript(_SCHEMA)
        conn.commit()
    finally:
        conn.close()


def get_conn() -> Iterator[sqlite3.Connection]:
    """FastAPI dependency: one short-lived connection per request."""
    conn = connect()
    try:
        yield conn
    finally:
        conn.close()
