"""
PHASE 5: SQLite connection and schema.

Why SQLite?
  * It is built into Python (`sqlite3`), so there is no server to install.
  * The whole database is a single file (prediction_history.db). It is
    created automatically on first use and is excluded from Git.
  * It is plenty for one user saving a few thousand predictions.

Safety rules followed everywhere in the database package:
  * Every value goes through `?` placeholders (parameterized SQL), so text
    typed by a user can never change the query (no SQL injection).
  * Every connection is closed even when an error occurs (context manager).
  * Writes are committed only when the whole block succeeds; otherwise they
    are rolled back.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import config

SCHEMA_VERSION = 1
_initialized: set[Path] = set()   # databases already checked in this process

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at    TEXT    NOT NULL,              -- local time 'YYYY-MM-DD HH:MM:SS'
    image_name    TEXT    NOT NULL,
    image_sha256  TEXT,                          -- fingerprint of the uploaded file
    image_width   INTEGER,
    image_height  INTEGER,
    thumbnail     BLOB,                          -- small JPEG preview (max 256 px)
    status        TEXT    NOT NULL
                  CHECK (status IN ('ok', 'low_confidence', 'rejected')),
    reason        TEXT,                          -- why rejected (if rejected)
    class_name    TEXT,                          -- NULL when rejected
    crop          TEXT,
    disease       TEXT,
    is_healthy    INTEGER CHECK (is_healthy IN (0, 1) OR is_healthy IS NULL),
    confidence    REAL    CHECK (confidence IS NULL OR (confidence >= 0 AND confidence <= 1)),
    top_k         TEXT    NOT NULL DEFAULT '[]', -- JSON list of the top-3 predictions
    user_crop     TEXT,                          -- crop the user said it was (optional)
    model_name    TEXT,
    inference_ms  REAL
);
CREATE INDEX IF NOT EXISTS idx_predictions_created_at ON predictions (created_at);
CREATE INDEX IF NOT EXISTS idx_predictions_crop       ON predictions (crop);
CREATE INDEX IF NOT EXISTS idx_predictions_class_name ON predictions (class_name);
"""


def resolve_db_path(db_path: str | Path | None = None) -> Path:
    """Use the given path (tests) or the configured one (AGRIVISION_DB_PATH)."""
    return Path(db_path) if db_path is not None else config.DATABASE_FILE


def init_db(db_path: str | Path | None = None) -> Path:
    """Create the database file and table if they do not exist (safe to call repeatedly)."""
    path = resolve_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.executescript(SCHEMA)
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")   # constant, not user input
        conn.commit()
    finally:
        conn.close()
    return path


@contextmanager
def get_connection(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """
    Usage:
        with get_connection() as conn:
            conn.execute("SELECT ... WHERE id = ?", (record_id,))

    Commits on success, rolls back on error, always closes the connection.
    """
    path = resolve_db_path(db_path)
    if path not in _initialized or not path.exists():
        init_db(path)
        _initialized.add(path)
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row          # rows behave like dicts: row["crop"]
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
