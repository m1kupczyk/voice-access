"""Template encryption: key file, tampering, account binding, migration and its interruption."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.api import admin as admin_cli
from src.api import template_migration as mig
from src.api.db import KEY_ID, VACUUM_PENDING, Database, open_database
from src.api.template_crypto import (
    REQUEST,
    TEMPLATE,
    TemplateCipher,
    TemplateDecryptError,
    TemplateKeyError,
    create_key,
    key_path,
    load_key,
    vector_to_bytes,
)
from tests.test_api import Env, cfg, env  # noqa: F401 - fixtures

MODEL = "m"
RNG = np.random.default_rng(0)


def vec() -> np.ndarray:
    return RNG.standard_normal(192).astype(np.float32)


# cipher and key file

def test_roundtrip_is_exact_and_nonces_differ(cipher: TemplateCipher) -> None:
    v = vec()
    a, b = (cipher.encrypt(v, TEMPLATE, 1, MODEL) for _ in range(2))
    assert a != b and vector_to_bytes(v) not in a
    assert vector_to_bytes(cipher.decrypt(a, TEMPLATE, 1, MODEL, v.size)) == vector_to_bytes(v)


def test_blob_is_bound_to_key_account_model_and_purpose(cipher: TemplateCipher) -> None:
    blob = cipher.encrypt(vec(), TEMPLATE, 1, MODEL)
    for args in ((TEMPLATE, 2, MODEL), (TEMPLATE, 1, "other"), (REQUEST, 1, MODEL)):
        with pytest.raises(TemplateDecryptError):
            cipher.decrypt(blob, *args, 192)
    with pytest.raises(TemplateDecryptError):
        TemplateCipher(os.urandom(32)).decrypt(blob, TEMPLATE, 1, MODEL, 192)
    for i in (0, 5, 40, len(blob) - 1):   # magic, nonce, ciphertext, tag
        bad = bytearray(blob)
        bad[i] ^= 1
        with pytest.raises(TemplateDecryptError):
            cipher.decrypt(bytes(bad), TEMPLATE, 1, MODEL, 192)
    with pytest.raises(TemplateDecryptError):
        cipher.decrypt(vector_to_bytes(vec()), TEMPLATE, 1, MODEL, 192)   # plaintext


def test_key_file(tmp_path: Path) -> None:
    path = tmp_path / "keys" / "k"
    with pytest.raises(TemplateKeyError, match="no template key"):
        load_key(path)
    created = create_key(path)
    assert path.stat().st_mode & 0o777 == 0o600
    assert load_key(path).key_id == created.key_id
    before = path.read_bytes()
    with pytest.raises(TemplateKeyError, match="never overwritten"):
        create_key(path)
    assert path.read_bytes() == before
    path.chmod(0o644)
    with pytest.raises(TemplateKeyError, match="chmod 600"):
        load_key(path)
    path.chmod(0o600)
    path.write_text("not a key")
    with pytest.raises(TemplateKeyError, match="damaged"):
        load_key(path)


# database

def test_wrong_key_is_refused_at_start(tmp_path: Path, cipher: TemplateCipher) -> None:
    path = tmp_path / "a.db"
    Database(path, cipher).close()   # empty database: the key is recorded already
    with pytest.raises(TemplateKeyError, match="encrypted with key"):
        Database(path, TemplateCipher(os.urandom(32)))
    Database(path, cipher).close()


def test_tools_without_the_key_cannot_read_templates(tmp_path: Path,
                                                     cipher: TemplateCipher) -> None:
    db = Database(tmp_path / "a.db", cipher)
    uid = db.create_user("spk01", 0.0)
    db.add_embedding(uid, MODEL, vec(), 0.0)
    db.close()
    db = Database(tmp_path / "a.db")
    assert db.count_embeddings(uid, MODEL) == 1 and db.list_attempts() == []
    with pytest.raises(TemplateKeyError):
        db.get_embeddings(uid, MODEL)
    db.close()


def test_blob_swapped_between_accounts_never_verifies(env: Env) -> None:  # noqa: F811
    """An attacker with write access to the database file puts their template on a victim."""
    victim, attacker = env.enroll("spk01", 220.0), env.enroll("spk02", 440.0)
    db = env.service.db
    db.execute("UPDATE embeddings SET vector = (SELECT vector FROM embeddings WHERE user_id = ?) "
               "WHERE user_id = ?", (attacker, victim))
    ch = env.challenge(victim)
    env.say(ch["digits"])
    r = env.verify(victim, ch["nonce"], hz=440.0)
    assert r.status_code == 500 and r.json() == {"detail": "voice template unreadable"}
    assert db.count("attempts") == 0   # no decision was made
    ch = env.client.post("/auth/voice/start", json={"login": "spk01"}).json()
    r = env.client.post(f"/auth/voice/verify?nonce={ch['nonce']}", content=b"x")
    assert r.status_code == 401
    row = db.get_user(victim)
    assert (row["auth_state"], row["voice_failures"]) == ("active", 0)


def test_no_plaintext_template_in_the_database_file(env: Env) -> None:  # noqa: F811
    uid = env.enroll("spk01")
    v = env.service.db.get_embeddings(uid, env.service.model_name)[0]
    assert vector_to_bytes(v) not in Path(env.service.db.path).read_bytes()


# migration

def old_database(path: Path, cipher: TemplateCipher) -> list[np.ndarray]:
    """Database as written before encryption: two accounts and one pending request sample."""
    vs = [vec() for _ in range(3)]
    db = Database(path, cipher)
    for i, name in enumerate(("spk01", "spk02")):
        uid = db.create_user(name, 0.0)
        db.add_embedding(uid, MODEL, vs[i], 0.0)
        db.execute("UPDATE embeddings SET vector = ? WHERE user_id = ?",
                   (vector_to_bytes(vs[i]), uid))
    db.execute("INSERT INTO enroll_requests (user_id, kind, status, model_name, dim, embedding, "
               "session_method, created_at, expires_at) VALUES (1, 'add_sample', 'pending', ?, ?, "
               "?, 'voice', 0, 1)", (MODEL, 192, vector_to_bytes(vs[2])))
    db.log_attempt(user_id=1, created_at=1.0, accepted=1, score=0.7)
    db.execute("DROP TABLE meta")
    db.close()
    return vs


def assert_migrated(path: Path, cipher: TemplateCipher, vs: list[np.ndarray]) -> None:
    db = Database(path, cipher)
    for uid in (1, 2):
        assert vector_to_bytes(db.get_embeddings(uid, MODEL)[0]) == vector_to_bytes(vs[uid - 1])
    r = db.execute("SELECT * FROM enroll_requests").fetchone()
    assert vector_to_bytes(db.decrypt_request(r)) == vector_to_bytes(vs[2])
    assert db.list_attempts()[0]["score"] == 0.7
    db.close()
    raw = path.read_bytes()
    assert not any(vector_to_bytes(v) in raw for v in vs)


def backups(path: Path) -> list[Path]:
    return sorted(path.parent.glob("*.plaintext-*.db"))


def test_migration_keeps_a_backup(tmp_path: Path, cipher: TemplateCipher) -> None:
    path = tmp_path / "old.db"
    vs = old_database(path, cipher)
    with pytest.raises(TemplateKeyError, match="encrypt-db"):
        Database(path, cipher)
    out = mig.encrypt_database(path, cipher)
    assert out["encrypted"] == {"embeddings": 2, "enroll_requests": 1}
    assert_migrated(path, cipher, vs)
    assert backups(path) == [out["backup"]]
    assert out["backup"].stat().st_mode & 0o777 == 0o600
    assert vector_to_bytes(vs[0]) in out["backup"].read_bytes()   # readable, as documented
    again = mig.encrypt_database(path, cipher)
    assert again["encrypted"] == {"embeddings": 0, "enroll_requests": 0} and again["backup"] is None
    with pytest.raises(TemplateKeyError, match="encrypted with key"):
        mig.encrypt_database(path, TemplateCipher(os.urandom(32)))
    assert_migrated(path, cipher, vs)


def test_migration_interrupted_before_commit(tmp_path: Path, cipher: TemplateCipher,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "old.db"
    vs = old_database(path, cipher)
    calls = []

    def stop_at_third(*a: Any) -> bytes:
        calls.append(a)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return TemplateCipher.encrypt(cipher, *a)

    monkeypatch.setattr(cipher, "encrypt", stop_at_third)
    with pytest.raises(KeyboardInterrupt):
        mig.encrypt_database(path, cipher)
    monkeypatch.undo()
    with sqlite3.connect(path) as c:   # nothing half-done
        assert [r[0] for r in c.execute("SELECT vector FROM embeddings ORDER BY id")] \
            == [vector_to_bytes(v) for v in vs[:2]]
    with pytest.raises(TemplateKeyError, match="encrypt-db"):
        Database(path, cipher)
    mig.encrypt_database(path, cipher)
    assert_migrated(path, cipher, vs)
    assert len(backups(path)) == 2   # neither backup is removed


def test_migration_interrupted_before_vacuum(tmp_path: Path, cipher: TemplateCipher,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "old.db"
    vs = old_database(path, cipher)
    real = Database.execute

    def no_vacuum(self: Database, sql: str, params: tuple[Any, ...] = ()) -> sqlite3.Cursor:
        if sql == "VACUUM":
            raise KeyboardInterrupt
        return real(self, sql, params)

    monkeypatch.setattr(Database, "execute", no_vacuum)
    with pytest.raises(KeyboardInterrupt):
        mig.encrypt_database(path, cipher)
    monkeypatch.undo()
    with sqlite3.connect(path) as c:
        assert dict(c.execute("SELECT key, value FROM meta")) == {KEY_ID: cipher.key_id,
                                                                  VACUUM_PENDING: "1"}
    with pytest.raises(TemplateKeyError, match="encrypt-db"):
        Database(path, cipher)
    mig.encrypt_database(path, cipher)
    assert_migrated(path, cipher, vs)
    assert len(backups(path)) == 1


def test_cli(cfg: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
             capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(admin_cli, "load_api_config", lambda _: cfg)
    path = Path(cfg["api"]["db_path"])
    key = key_path(cfg)
    key.unlink()
    admin_cli.main(["init-key"])
    assert key.read_text().strip() not in capsys.readouterr().out
    vs = old_database(path, load_key(key))
    admin_cli.main(["encrypt-db"])
    assert "READABLE" in capsys.readouterr().out
    assert_migrated(path, load_key(key), vs)
    key.unlink()
    with pytest.raises(TemplateKeyError, match="restore the key"):
        open_database(cfg)
    with pytest.raises(SystemExit, match="restore that key"):   # a new key would not help
        admin_cli.main(["init-key"])
    assert not key.exists()


def test_approval_encrypts_the_sample_again(env: Env) -> None:  # noqa: F811
    uid = env.enroll("spk01")
    db, svc = env.service.db, env.service
    ch = env.client.post("/auth/voice/start", json={"login": "spk01"}).json()
    env.say(ch["digits"])
    from tests.test_api import wav_bytes
    assert env.client.post(f"/auth/voice/verify?nonce={ch['nonce']}",
                           content=wav_bytes(220.0)).status_code == 200
    import base64
    audio = base64.b64encode(wav_bytes(220.0)).decode()
    r = env.client.post("/auth/me/enroll-requests/sample", json={"audio_base64": audio})
    assert r.status_code == 200 and r.json()["status"] == "pending", r.text
    row = db.execute("SELECT * FROM enroll_requests").fetchone()
    sample = db.decrypt_request(row)
    with pytest.raises(TemplateDecryptError):   # not usable as a template by itself
        db.cipher.decrypt(row["embedding"], TEMPLATE, uid, svc.model_name, int(row["dim"]))
    r = env.client.post(f"/admin/enroll-requests/{row['id']}/approve")
    assert r.status_code == 200, r.text
    blobs = [b["vector"] for b in db.execute("SELECT vector FROM embeddings ORDER BY id")]
    assert len(blobs) == 2 and blobs[1] != row["embedding"]
    assert vector_to_bytes(db.get_embeddings(uid, svc.model_name)[1]) == vector_to_bytes(sample)
