"""SQLite schema and queries. Stores embeddings and attempt logs only, never audio.

Embeddings are encrypted with the cipher given to `Database` (src.api.template_crypto). Tools that
only read attempts open the database without a cipher; embedding access then raises.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.api.template_crypto import (
    REQUEST,
    TEMPLATE,
    TemplateCipher,
    TemplateKeyError,
    is_plaintext,
    key_path,
    load_key,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL UNIQUE,
    created_at  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS embeddings (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    model_name  TEXT NOT NULL,
    dim         INTEGER NOT NULL,
    vector      BLOB NOT NULL,
    created_at  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS challenges (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    nonce       TEXT NOT NULL UNIQUE,
    digits      TEXT NOT NULL,
    created_at  REAL NOT NULL,
    expires_at  REAL NOT NULL,
    used_at     REAL
);
CREATE TABLE IF NOT EXISTS attempts (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id      INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    challenge_id INTEGER REFERENCES challenges(id) ON DELETE CASCADE,
    created_at   REAL NOT NULL,
    expected     TEXT,
    asr_text     TEXT,
    recognized   TEXT,
    digits_ok    INTEGER,
    score        REAL,
    threshold    REAL,
    score_ok     INTEGER,
    cm_score     REAL,
    cm_ok        INTEGER,
    accepted     INTEGER NOT NULL,
    reason       TEXT,
    latency_s    REAL,
    scenario     TEXT,
    reject_reason TEXT
);
CREATE TABLE IF NOT EXISTS relabels (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    attempt_id   INTEGER NOT NULL REFERENCES attempts(id) ON DELETE CASCADE,
    old_scenario TEXT,
    new_scenario TEXT NOT NULL,
    note         TEXT,
    created_at   REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_embeddings_user ON embeddings(user_id, model_name);
CREATE INDEX IF NOT EXISTS idx_attempts_user ON attempts(user_id);
-- auth / admin layer (additive; the tables above keep their columns)
CREATE TABLE IF NOT EXISTS admins (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    login         TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    created_at    REAL NOT NULL,
    failures      INTEGER NOT NULL DEFAULT 0,
    locked_until  REAL,
    last_login_at REAL
);
CREATE TABLE IF NOT EXISTS sessions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    token_hash  TEXT NOT NULL UNIQUE,
    user_id     INTEGER REFERENCES users(id) ON DELETE CASCADE,
    admin_id    INTEGER REFERENCES admins(id) ON DELETE CASCADE,
    method      TEXT NOT NULL,
    created_at  REAL NOT NULL,
    expires_at  REAL NOT NULL,
    revoked_at  REAL,
    CHECK ((user_id IS NULL) <> (admin_id IS NULL))
);
CREATE TABLE IF NOT EXISTS auth_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at  REAL NOT NULL,
    event       TEXT NOT NULL,
    attempt_id  INTEGER REFERENCES attempts(id) ON DELETE SET NULL
);
CREATE TABLE IF NOT EXISTS settings (
    key         TEXT PRIMARY KEY,
    value       TEXT NOT NULL,
    updated_at  REAL NOT NULL,
    updated_by  INTEGER REFERENCES admins(id) ON DELETE SET NULL
);
CREATE TABLE IF NOT EXISTS audit_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  REAL NOT NULL,
    admin_id    INTEGER REFERENCES admins(id) ON DELETE SET NULL,
    admin_login TEXT,
    action      TEXT NOT NULL,
    target      TEXT,
    old_value   TEXT,
    new_value   TEXT
);
-- user requests from /konto: one more voice sample (embedding only, never audio) or an
-- in-person re-enrollment; at most one pending request per user (partial unique index)
CREATE TABLE IF NOT EXISTS enroll_requests (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id        INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    kind           TEXT NOT NULL CHECK (kind IN ('add_sample', 'reenroll')),
    status         TEXT NOT NULL CHECK (status IN ('pending', 'approved', 'rejected', 'expired')),
    model_name     TEXT,
    dim            INTEGER,
    embedding      BLOB CHECK (embedding IS NULL OR kind = 'add_sample'),
    score          REAL,
    threshold      REAL,
    speech_seconds REAL,
    session_method TEXT NOT NULL,
    created_at     REAL NOT NULL,
    expires_at     REAL NOT NULL,
    decided_at     REAL,
    decided_by     INTEGER REFERENCES admins(id) ON DELETE SET NULL,
    note           TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_enroll_requests_pending
    ON enroll_requests(user_id) WHERE status = 'pending';
-- every recording offered as an enrollment: outcome of the quality check, no audio, no embedding
CREATE TABLE IF NOT EXISTS enroll_attempts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at      REAL NOT NULL,
    name            TEXT NOT NULL,
    route           TEXT NOT NULL,
    accepted        INTEGER NOT NULL,
    reasons         TEXT NOT NULL,
    warnings        TEXT NOT NULL,
    speech_seconds  REAL,
    speech_dbfs     REAL,
    snr_db          REAL,
    clip_fraction   REAL,
    consistency     REAL
);
-- times measured by the browser, one row per scored attempt; statistics only
CREATE TABLE IF NOT EXISTS client_timings (
    attempt_id          INTEGER PRIMARY KEY REFERENCES attempts(id) ON DELETE CASCADE,
    created_at          REAL NOT NULL,
    recording_s         REAL NOT NULL,
    request_s           REAL NOT NULL,
    click_to_decision_s REAL NOT NULL,
    stop_to_decision_s  REAL NOT NULL
);
-- template_key_id: fingerprint of the key the embeddings are encrypted with
CREATE TABLE IF NOT EXISTS meta (
    key         TEXT PRIMARY KEY,
    value       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);
CREATE INDEX IF NOT EXISTS idx_sessions_admin ON sessions(admin_id);
CREATE INDEX IF NOT EXISTS idx_auth_events_user ON auth_events(user_id, event);
"""

# Columns added after the first schema version; ALTER TABLE adds them to existing databases.
# Additive only: existing columns are never changed, so stored attempts and live_stats stay valid.
MIGRATIONS: dict[str, dict[str, str]] = {
    "attempts": {"scenario": "TEXT", "reject_reason": "TEXT",
                 "cm_threshold": "REAL", "git_commit": "TEXT", "source": "TEXT",
                 # parts of latency_s, except receive_s (reading the upload, before latency_s)
                 "receive_s": "REAL", "decode_s": "REAL", "wait_s": "REAL", "cm_s": "REAL",
                 "asr_s": "REAL", "speaker_s": "REAL", "duration_s": "REAL"},
    "challenges": {"purpose": "TEXT"},
    # sample checks of a user request (cm_* NULL when the CM is disabled); admin view only
    "enroll_requests": {"cm_score": "REAL", "cm_threshold": "REAL", "reject_reason": "TEXT"},
    "users": {"pin_hash": "TEXT", "auth_state": "TEXT NOT NULL DEFAULT 'active'",
              "voice_failures": "INTEGER NOT NULL DEFAULT 0",
              "pin_failures": "INTEGER NOT NULL DEFAULT 0", "locked_until": "REAL"},
}

# Indexes on migrated columns (created after MIGRATIONS ran).
POST_MIGRATION = """
CREATE INDEX IF NOT EXISTS idx_attempts_source ON attempts(source);
"""


@dataclass(frozen=True)
class ChallengeRow:
    id: int
    user_id: int
    nonce: str
    digits: str
    created_at: float
    expires_at: float
    used_at: float | None
    purpose: str | None = None


KEY_ID = "template_key_id"
VACUUM_PENDING = "template_vacuum_pending"   # set by the migration until old pages are wiped
MIGRATE_HINT = "stop the server and run python -m src.api.admin encrypt-db"

class Database:
    """Thread-safe wrapper around one SQLite connection (FastAPI runs sync routes in a pool)."""

    def __init__(self, path: str | Path, cipher: TemplateCipher | None = None) -> None:
        self.path = str(path)
        self._cipher = cipher
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._lock = threading.RLock()  # re-entrant: transaction() wraps _exec calls
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._migrate()
            self._conn.executescript(POST_MIGRATION)
        if cipher is not None:
            try:
                self._check_key(cipher)
            except TemplateKeyError:
                self.close()
                raise

    def _migrate(self) -> None:
        for table, cols in MIGRATIONS.items():
            have = {r["name"] for r in self._conn.execute(f"PRAGMA table_info({table})")}
            for col, decl in cols.items():
                if col not in have:
                    self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")

    # template encryption

    def get_meta(self, key: str) -> str | None:
        r = self._exec("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return None if r is None else str(r["value"])

    def count_plaintext(self) -> int:
        """Embeddings and pending request samples stored before encryption."""
        rows = self._exec("SELECT vector AS b, dim FROM embeddings UNION ALL SELECT embedding, dim "
                          "FROM enroll_requests WHERE embedding IS NOT NULL").fetchall()
        return sum(is_plaintext(r["b"], int(r["dim"])) for r in rows)

    def _check_key(self, cipher: TemplateCipher) -> None:
        """Refuse a database that is not fully migrated or was encrypted with another key."""
        stored = self.get_meta(KEY_ID)
        if stored is not None and stored != cipher.key_id:
            raise TemplateKeyError(f"{self.path}: templates are encrypted with key {stored}, "
                                   f"the configured key is {cipher.key_id}")
        if self.count_plaintext() or self.get_meta(VACUUM_PENDING) is not None:
            raise TemplateKeyError(f"{self.path}: voice templates are not (fully) encrypted; "
                                   + MIGRATE_HINT)
        if stored is None:
            self._exec("INSERT INTO meta (key, value) VALUES (?, ?)", (KEY_ID, cipher.key_id))

    @property
    def cipher(self) -> TemplateCipher:
        if self._cipher is None:
            raise TemplateKeyError(f"{self.path} was opened without the template key")
        return self._cipher

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _exec(self, sql: str, params: tuple[Any, ...] = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.execute(sql, params)

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> sqlite3.Cursor:
        """Run one statement (autocommit unless inside transaction())."""
        return self._exec(sql, params)

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Hold the lock and run the block in one IMMEDIATE transaction (rollback on error)."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            self._conn.execute("COMMIT")

    # users
    def get_user_by_name(self, name: str) -> sqlite3.Row | None:
        return self._exec("SELECT * FROM users WHERE name = ?", (name,)).fetchone()

    def get_user(self, user_id: int) -> sqlite3.Row | None:
        return self._exec("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()

    def create_user(self, name: str, now: float) -> int:
        cur = self._exec("INSERT INTO users (name, created_at) VALUES (?, ?)", (name, now))
        return int(cur.lastrowid)

    def delete_user(self, user_id: int) -> dict[str, int]:
        """Delete a user and (via ON DELETE CASCADE) all dependent rows; return deleted counts.

        The enrollment log knows the account by name only (rejected before it existed).
        """
        with self._lock:
            c = self._conn
            counts = {t: int(c.execute(f"SELECT COUNT(*) FROM {t} WHERE user_id = ?",
                                       (user_id,)).fetchone()[0])
                      for t in ("embeddings", "challenges", "attempts")}
            counts["enroll_attempts"] = c.execute(
                "DELETE FROM enroll_attempts WHERE name = (SELECT name FROM users WHERE id = ?)",
                (user_id,)).rowcount
            counts["users"] = c.execute("DELETE FROM users WHERE id = ?", (user_id,)).rowcount
        return counts

    # embeddings
    def add_embedding(self, user_id: int, model_name: str, vector: np.ndarray, now: float) -> int:
        v = np.asarray(vector, dtype=np.float32).ravel()
        blob = self.cipher.encrypt(v, TEMPLATE, user_id, model_name)
        cur = self._exec(
            "INSERT INTO embeddings (user_id, model_name, dim, vector, created_at) "
            "VALUES (?, ?, ?, ?, ?)", (user_id, model_name, int(v.size), blob, now))
        return int(cur.lastrowid)

    def replace_embeddings(self, user_id: int, model_name: str, vector: np.ndarray,
                           now: float) -> int:
        """Delete the user's embeddings of `model_name` and store `vector`, atomically.

        Returns the number of embeddings removed; other models' embeddings are kept.
        """
        with self.transaction() as c:
            removed = c.execute("DELETE FROM embeddings WHERE user_id = ? AND model_name = ?",
                                (user_id, model_name)).rowcount
            self.add_embedding(user_id, model_name, vector, now)
        return int(removed)

    def get_embeddings(self, user_id: int, model_name: str) -> list[np.ndarray]:
        rows = self._exec(
            "SELECT dim, vector FROM embeddings WHERE user_id = ? AND model_name = ? ORDER BY id",
            (user_id, model_name)).fetchall()
        return [self.cipher.decrypt(r["vector"], TEMPLATE, user_id, model_name, int(r["dim"]))
                for r in rows]

    def count_embeddings(self, user_id: int, model_name: str) -> int:
        """Number of templates without decrypting them."""
        return int(self._exec("SELECT COUNT(*) FROM embeddings WHERE user_id = ? "
                              "AND model_name = ?", (user_id, model_name)).fetchone()[0])

    # A sample waiting for approval is bound to the request purpose: it cannot serve as a template
    # until approve() decrypts it and add_embedding() encrypts it again for the account.
    def encrypt_request(self, vector: np.ndarray, user_id: int, model_name: str) -> bytes:
        return self.cipher.encrypt(vector, REQUEST, user_id, model_name)

    def decrypt_request(self, r: sqlite3.Row) -> np.ndarray:
        return self.cipher.decrypt(r["embedding"], REQUEST, int(r["user_id"]), r["model_name"],
                                   int(r["dim"]))

    # enrollment log
    def log_enrollment(self, name: str, route: str, now: float, reasons: Sequence[str],
                       warnings: Sequence[str], metrics: Mapping[str, float | None]) -> None:
        """One checked recording; reasons empty = accepted by the quality check."""
        cols = ("speech_seconds", "speech_dbfs", "snr_db", "clip_fraction", "consistency")
        self._exec(f"INSERT INTO enroll_attempts (created_at, name, route, accepted, reasons, "
                   f"warnings, {', '.join(cols)}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                   (now, name, route, int(not reasons), ",".join(reasons), ",".join(warnings),
                    *(metrics.get(c) for c in cols)))

    def list_enrollments(self) -> list[sqlite3.Row]:
        return self._exec("SELECT * FROM enroll_attempts ORDER BY id").fetchall()

    # challenges
    def create_challenge(
        self, user_id: int, nonce: str, digits: str, now: float, expires_at: float,
        purpose: str | None = None,
    ) -> int:
        cur = self._exec(
            "INSERT INTO challenges (user_id, nonce, digits, created_at, expires_at, purpose) "
            "VALUES (?, ?, ?, ?, ?, ?)", (user_id, nonce, digits, now, expires_at, purpose))
        return int(cur.lastrowid)

    def get_challenge(self, nonce: str) -> ChallengeRow | None:
        r = self._exec("SELECT * FROM challenges WHERE nonce = ?", (nonce,)).fetchone()
        return None if r is None else ChallengeRow(
            int(r["id"]), int(r["user_id"]), r["nonce"], r["digits"], float(r["created_at"]),
            float(r["expires_at"]), None if r["used_at"] is None else float(r["used_at"]),
            r["purpose"])

    def consume_challenge(self, nonce: str, now: float) -> bool:
        """Atomically mark an unused challenge as used; False if it was already used."""
        cur = self._exec(
            "UPDATE challenges SET used_at = ? WHERE nonce = ? AND used_at IS NULL", (now, nonce))
        return cur.rowcount == 1

    # attempts
    def log_attempt(self, **fields: Any) -> int:
        cols = ", ".join(fields)
        marks = ", ".join("?" for _ in fields)
        cur = self._exec(f"INSERT INTO attempts ({cols}) VALUES ({marks})", tuple(fields.values()))
        return int(cur.lastrowid)

    def add_client_timing(self, nonce: str, timing: Mapping[str, float], now: float,
                          max_age: float) -> bool:
        """Store browser times of the scored attempt of challenge `nonce`, once.

        False (nothing stored) if there is no such attempt, it is older than `max_age` seconds,
        already has times, or the server alone worked longer than the browser says it waited.
        """
        cur = self._exec(
            "INSERT OR IGNORE INTO client_timings SELECT a.id, ?, ?, ?, ?, ? FROM attempts a "
            "JOIN challenges c ON c.id = a.challenge_id WHERE c.nonce = ? "
            "AND a.latency_s IS NOT NULL AND a.latency_s <= ? AND a.created_at >= ?",
            (now, timing["recording_s"], timing["request_s"], timing["click_to_decision_s"],
             timing["stop_to_decision_s"], nonce, timing["request_s"], now - max_age))
        return cur.rowcount > 0

    def list_client_timings(self) -> list[sqlite3.Row]:
        return self._exec("SELECT * FROM client_timings ORDER BY attempt_id").fetchall()

    def get_attempt(self, attempt_id: int) -> sqlite3.Row | None:
        return self._exec("SELECT * FROM attempts WHERE id = ?", (attempt_id,)).fetchone()

    def relabel_attempt(self, attempt_id: int, scenario: str, now: float,
                        note: str | None = None) -> str | None:
        """Set an attempt's scenario label, record it in `relabels`; return the old label."""
        with self._lock:
            c = self._conn
            r = c.execute("SELECT scenario FROM attempts WHERE id = ?", (attempt_id,)).fetchone()
            if r is None:
                raise KeyError(f"attempt {attempt_id} not found")
            c.execute("BEGIN")
            try:
                c.execute("UPDATE attempts SET scenario = ? WHERE id = ?", (scenario, attempt_id))
                c.execute("INSERT INTO relabels (attempt_id, old_scenario, new_scenario, note, "
                          "created_at) VALUES (?, ?, ?, ?, ?)",
                          (attempt_id, r["scenario"], scenario, note, now))
                c.execute("COMMIT")
            except Exception:
                c.execute("ROLLBACK")
                raise
        return r["scenario"]

    def list_attempts(self, user_id: int | None = None) -> list[sqlite3.Row]:
        if user_id is None:
            return self._exec("SELECT * FROM attempts ORDER BY id").fetchall()
        return self._exec("SELECT * FROM attempts WHERE user_id = ? ORDER BY id",
                          (user_id,)).fetchall()

    def count(self, table: str) -> int:
        if table not in ("users", "embeddings", "challenges", "attempts"):
            raise ValueError(table)
        return int(self._exec(f"SELECT COUNT(*) FROM {table}").fetchone()[0])


def open_database(cfg: dict[str, Any]) -> Database:
    """The API database with the template key of the config; raises TemplateKeyError."""
    return Database(cfg["api"]["db_path"], load_key(key_path(cfg)))
