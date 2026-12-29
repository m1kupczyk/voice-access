"""Encrypt the voice templates of an existing database in place, after an unencrypted backup.

Steps: backup (SQLite backup API, checked), one transaction that encrypts every plaintext blob and
reads it back, then VACUUM so that no old value stays in free pages. An interruption before the
commit leaves the database as it was; one after it leaves a marker, the server refuses to start and
a second run finishes the job. The backup holds readable templates and is never deleted here.

Stop the server first. CLI: python -m src.api.admin encrypt-db [--config PATH] [--db PATH]
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.api.db import KEY_ID, VACUUM_PENDING, Database
from src.api.template_crypto import (
    REQUEST,
    TEMPLATE,
    TemplateCipher,
    TemplateKeyError,
    bytes_to_vector,
    is_plaintext,
    vector_to_bytes,
)

# table, blob column, purpose
_BLOBS = (("embeddings", "vector", TEMPLATE), ("enroll_requests", "embedding", REQUEST))


def backup_database(path: Path) -> Path:
    """Checked copy next to the database, readable by the owner only; never overwrites."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
    out = path.with_name(f"{path.stem}.plaintext-{stamp}.db")
    os.close(os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as src, \
            closing(sqlite3.connect(out)) as dst:
        src.backup(dst)
        if dst.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise RuntimeError(f"backup {out} failed its integrity check")
        if list(src.iterdump()) != list(dst.iterdump()):
            raise RuntimeError(f"backup {out} differs from {path}")
    return out


def encrypt_database(path: Path, cipher: TemplateCipher) -> dict[str, Any]:
    """Encrypt all plaintext templates of `path`; returns counts and the backup path (or None)."""
    if not path.is_file():
        raise TemplateKeyError(f"database not found: {path}")
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as con:
        has_meta = con.execute("SELECT 1 FROM sqlite_master WHERE name = 'meta'").fetchone()
        stored = con.execute("SELECT value FROM meta WHERE key = ?",
                             (KEY_ID,)).fetchone() if has_meta else None
    if stored is not None and stored[0] != cipher.key_id:
        raise TemplateKeyError(f"{path}: templates are encrypted with key {stored[0]}, "
                               f"the configured key is {cipher.key_id}")
    # Before anything opens the file for writing (Database adds missing tables and columns).
    backup = None if stored is not None else backup_database(path)
    db = Database(path)
    try:
        db.execute("PRAGMA secure_delete = ON")
        n = dict.fromkeys((t for t, _, _ in _BLOBS), 0)
        with db.transaction() as c:
            for table, col, purpose in _BLOBS:
                for r in c.execute(f"SELECT id, user_id, model_name, dim, {col} AS b FROM {table} "
                                   f"WHERE {col} IS NOT NULL").fetchall():
                    dim = int(r["dim"])
                    if not is_plaintext(r["b"], dim):
                        continue
                    blob = cipher.encrypt(bytes_to_vector(r["b"], dim), purpose, r["user_id"],
                                          r["model_name"])
                    back = cipher.decrypt(blob, purpose, r["user_id"], r["model_name"], dim)
                    if vector_to_bytes(back) != r["b"]:
                        raise RuntimeError(f"{table} {r['id']}: read-back differs")
                    c.execute(f"UPDATE {table} SET {col} = ? WHERE id = ?", (blob, r["id"]))
                    n[table] += 1
            if stored is None:
                c.execute("INSERT INTO meta (key, value) VALUES (?, ?)", (KEY_ID, cipher.key_id))
            if sum(n.values()):
                c.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, '1')",
                          (VACUUM_PENDING,))
        if db.get_meta(VACUUM_PENDING) is not None:
            db.execute("VACUUM")
            db.execute("DELETE FROM meta WHERE key = ?", (VACUUM_PENDING,))
    finally:
        db.close()
    Database(path, cipher).close()   # the check the server does at start
    return {"encrypted": n, "key_id": cipher.key_id, "backup": backup}
