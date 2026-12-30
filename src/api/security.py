"""Secrets handling: argon2id hashes for PINs and admin passwords, session tokens, PIN rules.

Plaintext PINs and passwords are only held in local variables while hashing or verifying;
they are never stored, logged or echoed in responses.
"""

from __future__ import annotations

import hashlib
import itertools
import secrets
from collections.abc import Mapping
from typing import Any

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError


class SecretHasher:
    """argon2id (argon2-cffi) with parameters from auth.password_hash."""

    def __init__(self, cfg: Mapping[str, Any]) -> None:
        self._ph = PasswordHasher(
            time_cost=int(cfg["time_cost"]), memory_cost=int(cfg["memory_cost_kib"]),
            parallelism=int(cfg["parallelism"]), hash_len=int(cfg["hash_len"]),
            salt_len=int(cfg["salt_len"]))
        # Verified against when the account is unknown, so timing does not reveal it.
        self._dummy = self._ph.hash(secrets.token_urlsafe(16))

    def hash(self, secret: str) -> str:
        return self._ph.hash(secret)

    def verify(self, stored_hash: str | None, secret: str) -> bool:
        """True if `secret` matches; a missing hash still costs one argon2 verification."""
        try:
            ok = self._ph.verify(stored_hash or self._dummy, secret)
        except (VerifyMismatchError, VerificationError, InvalidHashError):
            ok = False
        return bool(ok and stored_hash)

    def needs_rehash(self, stored_hash: str) -> bool:
        return self._ph.check_needs_rehash(stored_hash)


def new_token(n_bytes: int) -> str:
    return secrets.token_urlsafe(n_bytes)


def token_digest(token: str) -> str:
    """SHA-256 of a high-entropy session token; only this digest is stored."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _is_sequential(pin: str) -> bool:
    steps = {int(b) - int(a) for a, b in itertools.pairwise(pin)}
    return len(steps) == 1 and steps <= {1, -1}


def pin_problem(pin: str, min_len: int, max_len: int, rules: Mapping[str, Any]) -> str | None:
    """Reason a new PIN is rejected (never containing the PIN), or None if it is acceptable."""
    if not (pin.isascii() and pin.isdigit()) or not min_len <= len(pin) <= max_len:
        return f"PIN must be {min_len}-{max_len} digits"
    if bool(rules["reject_repeated"]) and len(set(pin)) == 1:
        return "PIN must not be one repeated digit"
    if bool(rules["reject_sequential"]) and _is_sequential(pin):
        return "PIN must not be a run of digits"
    if pin in {str(p) for p in rules["rejected"]}:
        return "PIN is too common"
    return None
