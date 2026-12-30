"""Authenticated encryption of voice templates (AES-256-GCM, `cryptography` library).

Every stored embedding is one blob: magic, random 96-bit nonce, ciphertext with a 128-bit tag. The
associated data name the purpose (account template or pending request sample), the account, the
model and the dimension, so a blob copied to another account, model or table does not decrypt.

The key is a file outside the repository and the database (`api.template_encryption.key_file`),
readable by its owner only. Losing it makes the templates unreadable: everybody enrolls again.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import stat
from pathlib import Path
from typing import Any

import numpy as np
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

MAGIC = b"VAT1"
KEY_BYTES = 32
NONCE_BYTES = 12
TAG_BYTES = 16
OVERHEAD = len(MAGIC) + NONCE_BYTES + TAG_BYTES
TEMPLATE, REQUEST = "template", "request"   # purposes; a request sample is never a valid template


class TemplateKeyError(ValueError):
    """Missing, unreadable, badly protected or wrong key, or a database that is not migrated."""


class TemplateDecryptError(ValueError):
    """A stored blob does not authenticate for this key, account, model and purpose."""


def vector_to_bytes(v: np.ndarray) -> bytes:
    return np.asarray(v, dtype="<f4").tobytes()


def bytes_to_vector(b: bytes, dim: int) -> np.ndarray:
    v = np.frombuffer(b, dtype="<f4")
    if v.size != dim:
        raise ValueError(f"embedding has {v.size} values, expected {dim}")
    return v.astype(np.float32)


def is_plaintext(blob: bytes, dim: int) -> bool:
    """True for a blob written before encryption (raw float32 values only)."""
    return len(blob) == 4 * dim


class TemplateCipher:
    def __init__(self, key: bytes) -> None:
        if len(key) != KEY_BYTES:
            raise TemplateKeyError(f"template key must have {KEY_BYTES} bytes, has {len(key)}")
        self._aead = AESGCM(key)
        # Public fingerprint stored in the database to recognize a wrong key at start.
        self.key_id = hashlib.sha256(b"voice-access template key id\0" + key).hexdigest()[:16]

    @staticmethod
    def _aad(purpose: str, user_id: int, model_name: str, dim: int) -> bytes:
        return json.dumps([MAGIC.decode(), purpose, int(user_id), model_name, int(dim)]).encode()

    def encrypt(self, v: np.ndarray, purpose: str, user_id: int, model_name: str) -> bytes:
        nonce = os.urandom(NONCE_BYTES)
        plain = vector_to_bytes(np.asarray(v).ravel())
        aad = self._aad(purpose, user_id, model_name, len(plain) // 4)
        return MAGIC + nonce + self._aead.encrypt(nonce, plain, aad)

    def decrypt(self, blob: bytes, purpose: str, user_id: int, model_name: str,
                dim: int) -> np.ndarray:
        if len(blob) != 4 * dim + OVERHEAD or not blob.startswith(MAGIC):
            raise TemplateDecryptError("stored template is not an encrypted embedding")
        nonce, body = blob[len(MAGIC):len(MAGIC) + NONCE_BYTES], blob[len(MAGIC) + NONCE_BYTES:]
        try:
            plain = self._aead.decrypt(nonce, body, self._aad(purpose, user_id, model_name, dim))
        except InvalidTag:
            raise TemplateDecryptError("stored template failed authentication (wrong key, "
                                       "changed data or a blob of another account)") from None
        return bytes_to_vector(plain, dim)


# key file

def key_path(cfg: dict[str, Any]) -> Path:
    return Path(cfg["api"]["template_encryption"]["key_file"]).expanduser()


def create_key(path: Path) -> TemplateCipher:
    """Write a new random key (mode 0600, directory 0700); never overwrites a file."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    key = os.urandom(KEY_BYTES)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        raise TemplateKeyError(f"key file {path} exists; it is never overwritten") from None
    with os.fdopen(fd, "wb") as f:
        f.write(base64.b64encode(key) + b"\n")
    return TemplateCipher(key)


def load_key(path: Path) -> TemplateCipher:
    """Read the key; refuses a file that other users of the computer can read."""
    try:
        mode = path.stat().st_mode
        raw = path.read_bytes()
    except FileNotFoundError:
        raise TemplateKeyError(
            f"no template key at {path}. New installation: python -m src.api.admin init-key. "
            "Existing encrypted database: restore the key from its backup") from None
    except OSError as e:
        raise TemplateKeyError(f"cannot read the template key {path}: {e.strerror}") from None
    if stat.S_IMODE(mode) & 0o077:
        raise TemplateKeyError(f"key file {path} is readable by others; run chmod 600 on it")
    try:
        key = base64.b64decode(raw.strip(), validate=True)
    except (binascii.Error, ValueError):
        raise TemplateKeyError(f"key file {path} is damaged") from None
    return TemplateCipher(key)
