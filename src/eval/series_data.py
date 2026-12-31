"""Data of a recording series for its analysis: offline scores, live attempts, enrollments.

Nothing here is public: rows carry speaker identifiers and attempt numbers. The database is opened
read-only. Rules: docs/ANALYSIS_PLAN.md, sections 3 and 8.
"""

from __future__ import annotations

import csv
import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.antispoof.replay import NoFramesError
from src.data.audio import load_audio
from src.data.own import MAIN_CONDITION, REPLAY_KIND, load_own_manifest
from src.eval.live_log import EXPIRED, impostor_targets, query
from src.verification.enroll_quality import NO_SPEECH
from src.verification.scoring import cosine_score

SCORE = "score:"            # column prefix in the offline table: cosine against one account
KEPT = ""                   # `exclusion` of an analysed attempt
BEFORE_SCORING = "refused_before_scoring"
OTHER_ACCOUNT = "other_account"
OBJECTIVE = "objective:"    # prefix of exclusions taken from the database, not from the operator


# offline

class Scorer(Protocol):
    """Models of the frozen system; None = no speech, nothing to decide on."""

    def embed(self, path: str) -> np.ndarray: ...

    def attempt(self, path: str) -> tuple[str, float, np.ndarray] | None: ...

    def replay(self, path: str) -> float | None: ...


class FrozenScorer:
    """ECAPA, Whisper and the replay detector as configured for the API."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        from src.api.service import load_replay_detector
        from src.challenge.asr import WhisperASR
        from src.models.ecapa import EcapaEmbedder

        self.cfg = cfg
        self.embedder, self.asr = EcapaEmbedder(cfg), WhisperASR(cfg)
        self.cm, _ = load_replay_detector(cfg)
        self.asr.warmup()

    def _load(self, path: str) -> np.ndarray:
        return load_audio(path, self.cfg, vad=bool(self.cfg["ecapa"]["vad"]))

    def embed(self, path: str) -> np.ndarray:
        return self.embedder.embed(self._load(path))

    def replay(self, path: str) -> float | None:
        try:
            return float(self.cm.score(self._load(path)))
        except NoFramesError:
            return None

    def attempt(self, path: str) -> tuple[str, float, np.ndarray] | None:
        cm = self.replay(path)
        if cm is None:
            return None
        audio = self._load(path)
        _, recognized, _ = self.asr.recognize_digits(audio)
        return recognized, cm, self.embedder.embed(audio)


def load_index(cfg: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    """Series index with paths on disk, and indexed files that are missing."""
    df, missing = load_own_manifest(cfg)
    if len(df):
        df["session"] = df["session"].astype(int)
    return df, missing


def score_offline(cfg: dict[str, Any], index: pd.DataFrame, scorer: Scorer) -> pd.DataFrame:
    """Score every digit clip and replay of the test session against every offline template."""
    s = cfg["own_corpus"]["active_series"]
    root = Path(cfg["paths"]["own_root"])
    free = index[(index["kind"] == "free") & index["session"].isin(s["free_speech_sessions"])
                 & (index["condition"] == MAIN_CONDITION)]
    templates = {spk: np.mean([scorer.embed(p) for p in g["path"]], axis=0)
                 for spk, g in free.groupby("speaker_id")}
    test = index[(index["session"] == int(s["replay_session"]))
                 & index["kind"].isin(["digits", REPLAY_KIND])]
    rows = []
    for r in tqdm(list(test.itertuples(index=False)), desc="offline"):
        is_replay = r.kind == REPLAY_KIND
        row = {"clip": str(Path(r.path).relative_to(root)), "speaker": r.speaker_id,
               "kind": r.kind, "condition": r.condition,
               "device": r.device if is_replay else "", "distance": r.distance if is_replay else "",
               "unit": str(Path(r.source_clip if is_replay else r.path).relative_to(root)),
               "prompt": "".join(c for c in str(r.prompt) if c.isdigit()),
               "recognized": "", "scored": True, "cm_score": np.nan}
        if is_replay:
            cm = scorer.replay(r.path)
            row |= {"scored": cm is not None, "cm_score": np.nan if cm is None else cm}
        elif (res := scorer.attempt(r.path)) is None:
            row["scored"] = False
        else:
            row |= {"recognized": res[0], "cm_score": res[1],
                    **{SCORE + a: cosine_score(e, res[2]) for a, e in templates.items()}}
        rows.append(row)
    cols = ["clip", "speaker", "kind", "condition", "device", "distance", "unit", "prompt",
            "recognized", "scored", "cm_score", *(SCORE + a for a in templates)]
    return pd.DataFrame(rows, columns=cols)


def read_scores(path: Path, index: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Scores stored by an earlier run; ValueError unless they cover exactly the current index."""
    text = ("clip", "speaker", "kind", "condition", "device", "distance", "unit", "prompt",
            "recognized")
    df = pd.read_csv(path, dtype=dict.fromkeys(text, str))
    df[list(text)] = df[list(text)].fillna("")
    s, root = cfg["own_corpus"]["active_series"], Path(cfg["paths"]["own_root"])
    test = index[(index["session"] == int(s["replay_session"]))
                 & index["kind"].isin(["digits", REPLAY_KIND])]
    if set(df["clip"]) != {str(Path(p).relative_to(root)) for p in test["path"]}:
        raise ValueError("stored scores do not match the index; run without --reuse-scores")
    return df


def offline_trials(utts: pd.DataFrame, condition: str = MAIN_CONDITION) -> pd.DataFrame:
    """One row per digit clip and claimed account of one condition."""
    d = utts[(utts["kind"] == "digits") & (utts["condition"] == condition) & utts["scored"]]
    accounts = [c for c in utts if c.startswith(SCORE)]
    base = pd.DataFrame({"speaker": d["speaker"], "unit": d["unit"], "cm_score": d["cm_score"],
                         "digits_ok": d["recognized"] == d["prompt"]})
    parts = [base.assign(claimed=a.removeprefix(SCORE), score=d[a].astype(float))
             for a in accounts]
    cols = ["speaker", "unit", "cm_score", "digits_ok", "claimed", "score"]
    return (pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols))[cols]


def _trials(df: pd.DataFrame, error: Any) -> pd.DataFrame:
    return pd.DataFrame({"speaker": df["speaker"], "claimed": df["claimed"], "unit": df["unit"],
                         "error": np.asarray(error, dtype=int)}).reset_index(drop=True)


def offline_errors(tr: pd.DataFrame, threshold: float, cm_threshold: float
                   ) -> dict[str, pd.DataFrame]:
    """Trial tables of the offline access measures at one speaker threshold."""
    own = tr["speaker"] == tr["claimed"]
    imp, gen = tr[~own], tr[own]
    # person without a template still belongs to BPCER, which needs no account
    live = tr.drop_duplicates("unit").assign(claimed=lambda x: x["speaker"])
    sp_i, sp_g = imp["score"] >= threshold, gen["score"] >= threshold
    return {
        "far_offline": _trials(imp, sp_i & imp["digits_ok"]),
        "far_offline_with_cm": _trials(
            imp, sp_i & imp["digits_ok"] & (imp["cm_score"] >= cm_threshold)),
        "far_offline_speaker_only": _trials(imp, sp_i),
        "frr_offline": _trials(
            gen, ~(sp_g & gen["digits_ok"] & (gen["cm_score"] >= cm_threshold))),
        "frr_offline_speaker_only": _trials(gen, ~sp_g),
        "bpcer_offline": _trials(live, live["cm_score"] < cm_threshold)}


def replay_errors(utts: pd.DataFrame, cm_threshold: float, devices: Iterable[str],
                  distances: Iterable[Any], condition: str = MAIN_CONDITION
                  ) -> dict[str, pd.DataFrame]:
    """APCER trial tables per playback device, and per device and distance (always all planned)."""
    r = utts[(utts["kind"] == REPLAY_KIND) & (utts["condition"] == condition) & utts["scored"]]
    r = r.assign(claimed=r["speaker"])
    out = {}
    for d in devices:
        x = r[r["device"] == d]
        out[f"apcer_offline/{d}"] = _trials(x, x["cm_score"] >= cm_threshold)
        for cm in distances:
            y = x[x["distance"] == str(cm)]
            out[f"apcer_offline/{d}/{cm}"] = _trials(y, y["cm_score"] >= cm_threshold)
    return out


def missing_clips(cfg: dict[str, Any], index: pd.DataFrame, extra: str) -> pd.DataFrame:
    """Planned clips per person that are not on disk: speaker, kind, condition, device, missing."""
    s = cfg["own_corpus"]["active_series"]
    test, n_src = int(s["replay_session"]), int(s["replay_source_strings"])
    plan: list[tuple[Any, ...]] = [(x, "free", MAIN_CONDITION, "", "", 1)
                                   for x in s["free_speech_sessions"]]
    plan += [(sess, "digits", c, "", "", n) for sess, by in s["digit_strings"].items()
             for c, n in by.items() if c in (MAIN_CONDITION, extra)]
    strings = s["digit_strings"][test]           # a condition with fewer strings has fewer replays
    plan += [(test, REPLAY_KIND, c, d, str(cm), min(n_src, int(strings.get(c, 0))))
             for c, p in s["replay_plan"].items() if c in (MAIN_CONDITION, extra) for d in p["devices"] for cm in p["distances_cm"]]
    rows = []
    for spk, g in index.groupby("speaker_id"):
        for sess, kind, cond, dev, cm, n in plan:
            m = (g["session"] == int(sess)) & (g["kind"] == kind) & (g["condition"] == cond)
            if kind == REPLAY_KIND:
                m &= (g["device"] == dev) & (g["distance"] == cm)
            rows.append({"speaker": spk, "session": int(sess), "kind": kind, "condition": cond,
                         "device": dev, "distance": cm, "missing": max(n - int(m.sum()), 0)})
    df = pd.DataFrame(rows, columns=["speaker", "session", "kind", "condition", "device",
                                     "distance", "missing"])
    return df[df["missing"] > 0].reset_index(drop=True)


def replay_days(index: pd.DataFrame) -> pd.DataFrame:
    """Every replay whose source clip is in the index: speaker, clip and both recording dates."""
    day = index["recorded_at"].map(lambda t: datetime.fromisoformat(t).date().isoformat())
    source_day = index["source_clip"].map(dict(zip(index["path"], day, strict=True)))
    df = pd.DataFrame({"speaker": index["speaker_id"], "clip": index["path"].map(
        lambda p: Path(p).name), "source_day": source_day, "replay_day": day})
    return df[(index["kind"] == REPLAY_KIND) & source_day.notna()].reset_index(drop=True)


def replay_day_counts(days: pd.DataFrame, who: Iterable[str]) -> dict[str, int]:
    """Replays of `who` and how many of them were recorded on another day than their source."""
    d = days[days["speaker"].isin(set(who))]
    return {"n_replays": len(d), "n_other_day": int((d["source_day"] != d["replay_day"]).sum())}


# live

@dataclass
class Live:
    """Logged attempts joined with the database; `exclusion` is KEPT for analysed ones."""

    attempts: pd.DataFrame
    no_attempt: pd.DataFrame                    # log entries without an attempt number
    checks: dict[str, int] = field(default_factory=dict)


LIVE_COLUMNS = ("id", "speaker", "claimed", "block", "playback", "distance", "late",
                "first_after_start", "exclusion", "late_kept", "accepted", "cm_ok", "score",
                "asr_text", "latency_s", "receive_s", "decode_s", "wait_s", "cm_s", "asr_s",
                "speaker_s", "recording_s", "request_s", "stop_to_decision_s",
                "click_to_decision_s")


def _exclusion(a: dict[str, Any], row: dict[str, str], live: dict[str, Any]) -> str:
    """Reason to leave an attempt out, KEPT if none. Never looks at the outcome of a check.

    An operator's reason counts only if noted in time. Two facts of the database count always: the
    attempt was refused before scoring, or it was made on another account than the block needs.
    """
    if row["valid"] == "0" and row["late"] == "0":
        return row["reason"]
    if a["score"] is None:
        return OBJECTIVE + (EXPIRED if a["reject_reason"] == EXPIRED else BEFORE_SCORING)
    if row["block"] == "impostor":
        try:
            fits = a["claimed"] in impostor_targets(live, row["speaker"])
        except ValueError:                       # not in a group: any other account
            fits = a["claimed"] != row["speaker"]
    else:
        fits = a["claimed"] == row["speaker"]
    return KEPT if fits else OBJECTIVE + OTHER_ACCOUNT


def load_live(cfg: dict[str, Any], threshold: float, cm_threshold: float) -> Live:
    """Join the operator log with the database; ValueError if they do not belong together."""
    s = cfg["own_corpus"]["active_series"]
    log, db = Path(cfg["paths"]["own_root"]) / s["live"]["log_file"], Path(cfg["api"]["db_path"])
    entries: list[dict[str, str]] = []
    if log.is_file():
        with open(log, newline="", encoding="utf-8") as f:
            entries = list(csv.DictReader(f))
    if not db.is_file():
        if entries:
            raise ValueError(f"live log without a database: {db}")
        return Live(pd.DataFrame(columns=LIVE_COLUMNS), pd.DataFrame(columns=["speaker", "reason"]),
                    {"operator_attempts_not_in_log": 0, "logged_attempts_not_in_database": 0})
    stored = {int(r["id"]): r for r in query(
        db, "SELECT a.*, u.name AS claimed, c.recording_s, c.request_s, c.stop_to_decision_s, "
            "c.click_to_decision_s FROM attempts a JOIN users u ON u.id = a.user_id "
            "LEFT JOIN client_timings c ON c.attempt_id = a.id")}
    numbered = [e for e in entries if e["attempt_id"]]
    ids = [int(e["attempt_id"]) for e in numbered]
    if len(set(ids)) != len(ids):
        raise ValueError("live log names an attempt twice")
    tol, rows, gone = float(cfg["series_analysis"]["log_time_tolerance_seconds"]), [], 0
    for e in numbered:
        a = stored.get(int(e["attempt_id"]))
        if a is None:
            gone += 1
            continue
        if a["claimed"] != e["claimed"] or abs(
                datetime.fromisoformat(e["attempt_at"]).timestamp() - a["created_at"]) > tol:
            raise ValueError("live log and database disagree on an attempt: wrong database?")
        if a["score"] is not None and not (
                a["cm_threshold"] is not None
                and math.isclose(a["threshold"], threshold, rel_tol=0, abs_tol=1e-9)
                and math.isclose(a["cm_threshold"], cm_threshold, rel_tol=0, abs_tol=1e-9)):
            raise ValueError("an attempt was decided with other thresholds than the frozen ones")
        why = _exclusion(a, e, s["live"])
        rows.append({**a, "speaker": e["speaker"], "block": e["block"], "playback": e["playback"],
                     "distance": e["distance"], "late": int(e["late"]),
                     "first_after_start": int(e["first_after_start"]), "exclusion": why,
                     "late_kept": e["reason"] if e["valid"] == "0" and why == KEPT else ""})
    no_id = pd.DataFrame([{"speaker": e["speaker"], "reason": e["reason"]}
                          for e in entries if not e["attempt_id"]], columns=["speaker", "reason"])
    unlogged = sum(a["source"] == "operator" and i not in set(ids) for i, a in stored.items())
    return Live(pd.DataFrame(rows, columns=LIVE_COLUMNS), no_id,
                {"operator_attempts_not_in_log": unlogged,
                 "logged_attempts_not_in_database": gone})


def live_errors(att: pd.DataFrame, latency_limit: float) -> dict[str, pd.DataFrame]:
    """Trial tables of the live measures. Without a score there is a refusal, but no detector
    decision and no time. `wrong_digits` and attack tables count accepted attempts."""
    a = att.assign(unit=att["id"].astype(str), accepted=att["accepted"].astype(int))

    def block(name: str) -> pd.DataFrame:
        return a[a["block"] == name]

    gen, imp, wrong = block("genuine"), block("impostor"), block("wrong_digits")
    out = {"frr_live": _trials(gen, 1 - gen["accepted"]), "far_live": _trials(imp, imp["accepted"]),
           "wrong_digits_accepted": _trials(wrong, wrong["accepted"])}
    for name in ("replay_old", "replay_challenge"):
        b = block(name)
        d = b[b["score"].notna()]
        out[f"apcer_{name}"] = _trials(d, d["cm_ok"].astype(float) == 1)
        out[f"accepted_{name}"] = _trials(b, b["accepted"])
    t = a[a["latency_s"].notna() & (a["first_after_start"] == 0)]
    out["slow_attempts"] = _trials(t, t["latency_s"].astype(float) > latency_limit)
    return out


def exclusion_counts(live: Live, people: Iterable[str]) -> dict[str, Any]:
    """How many attempts were left out and why, for a set of people."""
    p = set(people)
    a, n = live.attempts, live.no_attempt
    a, n = a[a["speaker"].isin(p)], n[n["speaker"].isin(p)]
    why = Counter(a["exclusion"])
    kept = why.pop(KEPT, 0)
    return {"n_logged_attempts": len(a), "n_analysed": kept,
            "by_operator_in_time": {k: v for k, v in sorted(why.items())
                                    if not k.startswith(OBJECTIVE)},
            "by_database_facts": {k.removeprefix(OBJECTIVE): v for k, v in sorted(why.items())
                                  if k.startswith(OBJECTIVE)},
            "late_and_kept": dict(sorted(Counter(x for x in a["late_kept"] if x).items())),
            "log_entries_without_attempt": dict(sorted(Counter(n["reason"]).items()))}


# enrollment

def enrollment_rows(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Every recording offered as an enrollment, oldest first."""
    db = Path(cfg["api"]["db_path"])
    return query(db, "SELECT * FROM enroll_attempts ORDER BY id") if db.is_file() else []


def failed_enrollments(rows: Iterable[dict[str, Any]], people: Iterable[str], limit: int
                       ) -> tuple[set[str], set[str], dict[str, Any]]:
    """(people who tried, people whose enrollment failed, aggregate counts).

    Recordings without a voice (muted microphone) do not count. Failed: `limit` counted recordings
    and none accepted among them, even if a later one was accepted.
    """
    p = set(people)
    mine = [r for r in rows if r["name"] in p]
    counted: dict[str, list[bool]] = {}
    for r in mine:
        if r["reasons"] != NO_SPEECH:
            counted.setdefault(r["name"], []).append(bool(r["accepted"]))
    failed = {n for n, ok in counted.items() if len(ok) >= limit and not any(ok[:limit])}
    rejected = [r for r in mine if not r["accepted"]]
    return set(counted), failed, {
        "n_people": len(counted), "n_failed": len(failed),
        "n_unfinished": sum(len(ok) < limit and not any(ok) for ok in counted.values()),
        "n_enrolled_after_limit": sum(any(counted[n]) for n in failed),
        "n_recordings": sum(map(len, counted.values())),
        "n_rejected": sum(r["reasons"] != NO_SPEECH for r in rejected),
        "n_without_voice": sum(r["reasons"] == NO_SPEECH for r in rejected),
        "reasons": dict(sorted(Counter(
            x for r in rejected for x in r["reasons"].split(",")
            if x and x != NO_SPEECH).items()))}
