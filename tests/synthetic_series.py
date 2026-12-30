"""Made-up recording series with known errors, for tests only. No audio, no real people.

Files are empty; `FakeScorer` reads the planned outcome of a clip from `errors`. Attempt numbers
start at 700001 so that a leaked number is recognisable in any public file.
"""

from __future__ import annotations

import copy
import csv
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from src.api.db import Database
from src.api.template_crypto import TemplateCipher
from src.config import load_config
from src.data.own import INDEX_COLUMNS, OPTIONAL_COLUMNS, SERIES_COLUMNS, series_config
from src.eval import live_log

FIRST_ID = 700001
START = datetime.fromisoformat("2027-01-11T09:00:00+01:00")
DIFFERENT_DAY = ("spk01", "spk02", "spk07", "spk08")


def config(tmp: Path) -> dict[str, Any]:
    """The real config with every path of the series moved to `tmp`."""
    c = copy.deepcopy(load_config())
    c["paths"] |= {"results_dir": str(tmp / "results"), "manifests_dir": str(tmp / "manifests")}
    c["own_corpus"]["series"]["multi1"]["root"] = str(tmp / "multi")
    c["api"]["db_path"] = str(tmp / "api.db")
    c["eval"]["bootstrap"]["n_resamples"] = 200
    return series_config(c, "multi1")


class FakeScorer:
    """Every clip is accepted by all checks unless `errors[clip]` names what goes wrong.

    "digits", "speaker", "cm" (live clip rejected), "accepted" (replay passes), "silent", or
    "as:<account>" (the clip also matches that account).
    """

    def __init__(self, cfg: dict[str, Any], errors: dict[str, str]) -> None:
        self.root, self.errors = Path(cfg["paths"]["own_root"]), errors
        self.cm = float(cfg["own_corpus"]["active_series"]["frozen"]["cm_threshold"])

    def _of(self, path: str) -> tuple[str, str]:
        rel = str(Path(path).relative_to(self.root))
        return rel, self.errors.get(rel, "")

    @staticmethod
    def _axis(speaker: str) -> np.ndarray:
        return np.eye(16)[int(speaker[3:])]

    def embed(self, path: str) -> np.ndarray:
        return self._axis(self._of(path)[0][:5])

    def attempt(self, path: str) -> tuple[str, float, np.ndarray] | None:
        rel, e = self._of(path)
        if e == "silent":
            return None
        v = self._axis(rel[:5])
        if e == "speaker":
            v = np.eye(16)[15]
        elif e.startswith("as:"):
            v = v + self._axis(e[3:])
        return "9999" if e == "digits" else "1234", self.cm + (-1 if e == "cm" else 1), v

    def replay(self, path: str) -> float | None:
        e = self._of(path)[1]
        return None if e == "silent" else self.cm + (1 if e == "accepted" else -1)


class Series:
    """Builds the index, the database and the live log step by step."""

    def __init__(self, cfg: dict[str, Any], people: list[str]) -> None:
        self.cfg, self.people = cfg, people
        self.s = cfg["own_corpus"]["active_series"]
        self.root = Path(cfg["paths"]["own_root"])
        self.root.mkdir(parents=True)
        self.errors: dict[str, str] = {}
        self.rows: list[dict[str, Any]] = []
        self.log: list[dict[str, Any]] = []
        self.next_id, self.clock = FIRST_ID, START.timestamp() + 86400 * 5
        self.db = Database(cfg["api"]["db_path"], TemplateCipher(bytes(32)))
        self.users: dict[str, int] = {}

    def scorer(self, cfg: dict[str, Any]) -> FakeScorer:
        return FakeScorer(cfg, self.errors)

    # recordings

    def _clip(self, spk: str, sess: int, kind: str, rel: str, cond: str, when: datetime,
              device: str = "laptop_mic", distance: str = "", source: str = "") -> None:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
        self.rows.append({"speaker_id": spk, "session": sess, "date": when.date().isoformat(),
                          "kind": kind, "prompt": "" if kind == "free" else "1234",
                          "device": device, "path": rel, "distance": distance,
                          "source_clip": source, "series": "multi1",
                          "recorded_at": when.isoformat(), "condition": cond, "mic": "laptop_mic",
                          "room": "room_a"})

    def record(self, spk: str, other_mic: bool = True) -> None:
        """Both sessions and all planned replays of one person."""
        s2 = START + (timedelta(days=1) if spk in DIFFERENT_DAY else timedelta(hours=4))
        self._clip(spk, 1, "free", f"{spk}/s1/free_01.wav", "main", START)
        counts = self.s["digit_strings"]
        for n in range(1, counts[1]["main"] + 1):
            self._clip(spk, 1, "digits", f"{spk}/s1/digits_{n:02d}.wav", "main", START)
        for cond in ("main", *(("other_mic",) if other_mic else ())):
            count = counts[2][cond]
            tag = "" if cond == "main" else f"_{cond}"
            for n in range(1, count + 1):
                self._clip(spk, 2, "digits", f"{spk}/s2/digits{tag}_{n:02d}.wav", cond, s2)
            plan = self.s["replay_plan"][cond]
            for d in plan["devices"]:
                for cm in plan["distances_cm"]:
                    for n in range(1, min(self.s["replay_source_strings"], count) + 1):
                        self._clip(spk, 2, "replay", f"{spk}/s2/replay{tag}_{d}_{cm}_{n:02d}.wav",
                                   cond, s2, d, str(cm), f"{spk}/s2/digits{tag}_{n:02d}.wav")

    # live test

    def enroll(self, spk: str, *reasons: str) -> None:
        """Rejected recordings with `reasons`, then an accepted one unless the last is '-'."""
        for r in reasons:
            if r != "-":
                self.db.log_enrollment(spk, "enroll", self.clock, [r], [], {})
        if "-" not in reasons:
            self.db.log_enrollment(spk, "enroll", self.clock, [], [], {})
            self.users[spk] = self.db.create_user(spk, self.clock)

    def attempt(self, spk: str, block: str, accepted: bool, claimed: str | None = None, *,
                cm_ok: bool = True, scored: bool = True, reason: str = "", late: int = 0,
                latency: float = 1.5, first: int = 0, logged: bool = True) -> int:
        """One attempt in the database and, if `logged`, its line in the operator log."""
        claimed = claimed or spk
        f = self.s["frozen"]
        self.clock += 60
        values: dict[str, Any] = {
            "id": self.next_id, "user_id": self.users[claimed], "created_at": self.clock,
            "accepted": int(accepted), "scenario": self.s["live"]["blocks"][block],
            "source": "operator", "cm_threshold": f["cm_threshold"]}
        if scored:
            values |= {"score": 0.7, "threshold": f["speaker_threshold"], "cm_score": 3.0,
                       "cm_ok": int(cm_ok), "digits_ok": 1, "score_ok": 1, "latency_s": latency,
                       "asr_text": "jeden dwa trzy cztery"}
        else:
            values["reject_reason"] = "expired"
        self.db.log_attempt(**values)
        if logged:
            at = datetime.fromtimestamp(self.clock).astimezone().isoformat(timespec="seconds")
            replay = block.startswith("replay")
            self.log.append(dict.fromkeys(live_log.COLUMNS, "") | {
                "attempt_id": self.next_id, "speaker": spk, "claimed": claimed, "block": block,
                "playback": "phone" if replay else "", "distance": 20 if replay else "",
                "valid": int(not reason), "reason": reason, "late": late,
                "first_after_start": first, "attempt_at": at, "logged_at": at})
        self.next_id += 1
        return self.next_id - 1

    def live(self, spk: str) -> None:
        """The planned 49 attempts without any error; impostor attempts on enrolled accounts."""
        own = spk in self.users
        for block, n in self.cfg["series_analysis"]["live_targets"].items():
            if block == "impostor":
                for t in live_log.impostor_targets(self.s["live"], spk):
                    for _ in range(3 if t in self.users else 0):
                        self.attempt(spk, block, False, t)
            elif own:
                for _ in range(n):
                    self.attempt(spk, block, block == "genuine",
                                 cm_ok=not block.startswith("replay"))

    def write(self) -> None:
        cols = [*INDEX_COLUMNS, *OPTIONAL_COLUMNS, *SERIES_COLUMNS]
        for path, fields, rows in ((self.root / "recordings.csv", cols, self.rows),
                                   (self.root / "live_log.csv", live_log.COLUMNS, self.log)):
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)


def shorten(cfg: dict[str, Any]) -> dict[str, Any]:
    """The numbers of strings of the rehearsal config."""
    cfg["own_corpus"]["active_series"] |= {
        "digit_strings": {1: {"main": 5}, 2: {"main": 5, "other_mic": 2}},
        "replay_source_strings": 5}
    return cfg


def full_series(tmp: Path, people: int = 8, cfg: dict[str, Any] | None = None) -> Series:
    """`people` speakers with every planned clip and attempt, no errors; not written yet."""
    names = [f"spk{i:02d}" for i in range(1, people + 1)]
    s = Series(cfg or config(tmp), names)
    for p in names:
        s.record(p)
        s.enroll(p)
    for p in names:
        s.live(p)
    return s
