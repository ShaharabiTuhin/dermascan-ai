"""
history.py - scan history in a local SQLite file.

Privacy choices, made deliberately for a health-adjacent tool:
  * the uploaded image itself is NEVER stored - only its SHA-256,
    so a re-uploaded photo can be recognised without keeping it;
  * no accounts, no names, nothing leaves this machine;
  * history is a convenience ("what did I scan yesterday?"), not a
    medical record, and the UI says so.
"""

import hashlib
import logging
import sqlite3
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger(__name__)
_lock = threading.Lock()


class History:
    def __init__(self, db_path):
        self.db_path = Path(db_path)
        try:
            self._init_db()
        except (OSError, sqlite3.Error):
            # Read-only filesystem (e.g. Vercel serverless, where only
            # /tmp is writable): history is a convenience, never a
            # reason for the whole app to fail at import time.
            fallback = (Path(tempfile.gettempdir())
                        / "dermascan" / "history.sqlite3")
            log.warning("History DB %s is not writable; using %s",
                        self.db_path, fallback)
            self.db_path = fallback
            self._init_db()

    def _init_db(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS scans (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at  TEXT NOT NULL,
                    image_hash  TEXT NOT NULL,
                    top_code    TEXT NOT NULL,
                    top_name    TEXT NOT NULL,
                    confidence  REAL NOT NULL,
                    risk        TEXT NOT NULL,
                    engine      TEXT NOT NULL,
                    abcde_count INTEGER DEFAULT 0,
                    owner_hash  TEXT NOT NULL DEFAULT ''
                )""")
            # Migration-safe check for existing tables without abcde_count
            for ddl in (
                "ALTER TABLE scans ADD COLUMN abcde_count INTEGER DEFAULT 0",
                "ALTER TABLE scans ADD COLUMN owner_hash TEXT NOT NULL DEFAULT ''",
            ):
                try:
                    conn.execute(ddl)
                except sqlite3.OperationalError:
                    pass  # Column already exists

    def _connect(self):
        return sqlite3.connect(self.db_path)

    def add(self, image_bytes, top, engine, abcde_count=0, owner_hash=''):
        entry = {
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "image_hash": hashlib.sha256(image_bytes).hexdigest(),
            "top_code": top["code"],
            "top_name": top["name"],
            "confidence": top["confidence"],
            "risk": top["risk"],
            "engine": engine,
            "abcde_count": int(abcde_count),
            "owner_hash": owner_hash or "",
        }
        with _lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO scans (created_at, image_hash, top_code,"
                " top_name, confidence, risk, engine, abcde_count, owner_hash)"
                " VALUES (:created_at, :image_hash, :top_code,"
                " :top_name, :confidence, :risk, :engine, :abcde_count,"
                " :owner_hash)", entry)
        return entry

    def recent(self, limit=12, owner_hash=None):
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT created_at, top_code, top_name, confidence,"
                " risk, engine, abcde_count FROM scans"
                " WHERE engine != 'demo'"
                " AND (? IS NULL OR owner_hash = ?)"
                " ORDER BY id DESC LIMIT ?",
                (owner_hash, owner_hash, limit)).fetchall()
        return [dict(row) for row in rows]

    def clear(self, owner_hash=None):
        with _lock, self._connect() as conn:
            if owner_hash is None:
                conn.execute("DELETE FROM scans")
            else:
                conn.execute(
                    "DELETE FROM scans WHERE owner_hash = ?", (owner_hash,))

