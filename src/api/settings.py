"""Admin-editable policy settings (settings table) with defaults and ranges from auth.settings.

Only the lockout / session / PIN-length policy is editable. Biometric thresholds, the CM,
features, ASR and ECAPA come from config.yaml and results/ and are never stored here.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any

from src.api.db import Database


class SettingsError(ValueError):
    """Rejected settings change (unknown key, wrong type or out of range)."""


class SettingsStore:
    def __init__(self, db: Database, spec: Mapping[str, Mapping[str, Any]],
                 clock: Callable[[], float]) -> None:
        self.db = db
        self.spec = {k: {"default": int(v["default"]), "min": int(v["min"]), "max": int(v["max"])}
                     for k, v in spec.items()}
        self.clock = clock
        bad = self._problem(self.defaults())
        if bad:
            raise ValueError(f"auth.settings defaults invalid: {bad}")

    def defaults(self) -> dict[str, int]:
        return {k: v["default"] for k, v in self.spec.items()}

    def ranges(self) -> dict[str, dict[str, int]]:
        return {k: {"min": v["min"], "max": v["max"]} for k, v in self.spec.items()}

    def _problem(self, values: Mapping[str, Any]) -> str | None:
        for k, v in values.items():
            if k not in self.spec:
                return f"unknown or read-only setting: {k}"
            if isinstance(v, bool) or not isinstance(v, int):
                return f"{k} must be an integer"
            lo, hi = self.spec[k]["min"], self.spec[k]["max"]
            if not lo <= v <= hi:
                return f"{k} must be in [{lo}, {hi}]"
        if ("pin_length_min" in values and "pin_length_max" in values
                and values["pin_length_min"] > values["pin_length_max"]):
            return "pin_length_min must not exceed pin_length_max"
        return None

    def get_all(self) -> dict[str, int]:
        """Defaults overridden by stored values; a stored value no longer valid falls back."""
        out = self.defaults()
        for r in self.db.execute("SELECT key, value FROM settings").fetchall():
            if r["key"] in self.spec:
                v = json.loads(r["value"])
                if self._problem({r["key"]: v}) is None:
                    out[r["key"]] = v
        if self._problem(out) is not None:  # inconsistent pair after a config change
            out["pin_length_min"], out["pin_length_max"] = (self.spec["pin_length_min"]["default"],
                                                            self.spec["pin_length_max"]["default"])
        return out

    def get(self, key: str) -> int:
        return self.get_all()[key]

    def update(self, changes: Mapping[str, Any], admin_id: int | None
               ) -> list[tuple[str, int, int]]:
        """Validate the merged result, store changed keys; return (key, old, new) per change."""
        if not isinstance(changes, Mapping) or not changes:
            raise SettingsError("no settings given")
        unknown = self._problem(changes)
        if unknown:
            raise SettingsError(unknown)
        with self.db.transaction() as c:
            current = self.get_all()
            merged = {**current, **changes}
            bad = self._problem(merged)
            if bad:
                raise SettingsError(bad)
            now = self.clock()
            changed = [(k, current[k], int(v)) for k, v in changes.items() if current[k] != v]
            for k, _, new in changed:
                c.execute("INSERT INTO settings (key, value, updated_at, updated_by) "
                          "VALUES (?, ?, ?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value, "
                          "updated_at = excluded.updated_at, updated_by = excluded.updated_by",
                          (k, json.dumps(new), now, admin_id))
        return changed
