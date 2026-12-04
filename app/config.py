"""Runtime configuration.

The SQLite file location can be overridden with the MUSIC_DB_PATH
environment variable (tests use a temporary database this way).
"""
from __future__ import annotations

import os
from pathlib import Path

DEFAULT_DB_PATH = Path(os.environ.get("MUSIC_DB_PATH", "/data/music.db"))

MAX_SEGMENTS = 18
