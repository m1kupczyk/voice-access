"""Own-corpus index loader and validator, split mode and replay-detector splits.

Recordings live in <own_root>/<speaker_id>/s<session>/<kind>_<nn>.wav and are
listed in <own_root>/<index_file>, which record.py appends to.

Replay rows (kind=replay) are bona fide clips played back and re-recorded. For them
`device` is the playback device, `distance` the playback distance and `source_clip`
the index path of the played bona fide clip (relative to own_root, like `path`).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import load_config

INDEX_COLUMNS = ["speaker_id", "session", "date", "kind", "prompt", "device", "path"]
OPTIONAL_COLUMNS = ("distance", "source_clip")  # replay rows only; absent in older indexes
BONAFIDE_KINDS = ("free", "digits")
REPLAY_KIND = "replay"
KINDS = (*BONAFIDE_KINDS, REPLAY_KIND)
SPLIT_MODES = ("speaker_disjoint", "single_speaker")
FOLDS = ("dev", "eval", "dropped")


def index_path(cfg: dict[str, Any]) -> Path:
    """Location of the recordings index CSV."""
    return Path(cfg["paths"]["own_root"]) / cfg["own_corpus"]["index_file"]


def load_own_manifest(cfg: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    """Load the own-corpus index.

    Returns (manifest with absolute `path`, list of indexed files missing on disk).
    Rows whose file is missing are dropped from the manifest.
    """
    idx = index_path(cfg)
    if not idx.is_file():
        return pd.DataFrame(columns=INDEX_COLUMNS), []
    df = pd.read_csv(idx, dtype={"speaker_id": str, "prompt": str, "distance": str,
                                 "source_clip": str})
    bad = set(df["kind"]) - set(KINDS)
    if bad:
        raise ValueError(f"{idx}: unknown kind(s) {sorted(bad)}")
    root = Path(cfg["paths"]["own_root"])
    for col in OPTIONAL_COLUMNS:
        df[col] = df[col].fillna("").astype(str) if col in df else ""
    df["source_clip"] = df["source_clip"].map(lambda p: str(root / p) if p else "")
    full = df["path"].map(lambda p: root / p)
    exists = full.map(Path.is_file)
    missing = df.loc[~exists, "path"].tolist()
    df = df[exists].copy()
    df["path"] = full[exists].map(str)
    return df.reset_index(drop=True), missing


def split_mode(n_speakers: int, cfg: dict[str, Any]) -> str:
    """speaker_disjoint with >= own_corpus.min_speakers_disjoint speakers, else single_speaker."""
    n_min = int(cfg["own_corpus"]["min_speakers_disjoint"])
    return SPLIT_MODES[0] if n_speakers >= n_min else SPLIT_MODES[1]


def split_info(df: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    """`split_mode` and `n_speakers` for metrics.json."""
    n = int(df["speaker_id"].nunique())
    return {"split_mode": split_mode(n, cfg), "n_speakers": n}


def replay_corpus(df: pd.DataFrame, bonafide_kinds: list[str] | tuple[str, ...]) -> pd.DataFrame:
    """Bona fide (label 1) and replay (label 0) clips with their content group.

    `group` is the source clip: a bona fide clip's own path, a replay's `source_clip`.
    `src_session` / `src_kind` / `src_prompt` describe the source clip. Raises ValueError
    with a readable message if replay rows are missing or inconsistent.
    """
    bad = set(bonafide_kinds) - set(BONAFIDE_KINDS)
    if bad:
        raise ValueError(f"bona fide kinds must be in {BONAFIDE_KINDS}, got {sorted(bad)}")
    src = df[df["kind"].isin(BONAFIDE_KINDS)].set_index("path")
    bf = df[df["kind"].isin(bonafide_kinds)].copy()
    rp = df[df["kind"] == REPLAY_KIND].copy()
    if bf.empty or rp.empty:
        raise ValueError(f"own corpus has {len(bf)} bona fide and {len(rp)} replay recordings; "
                         "the replay detector needs both (kind=replay rows with device, "
                         "distance, source_clip)")
    no_dev = rp["device"].fillna("").astype(str).str.strip() == ""
    if no_dev.any():
        raise ValueError(f"{int(no_dev.sum())} replay rows have no playback device")
    unknown = ~rp["source_clip"].isin(src.index)
    if unknown.any():
        raise ValueError(f"{int(unknown.sum())} replay rows point to a source_clip that is not an "
                         f"indexed bona fide recording, e.g. {rp.loc[unknown, 'source_clip'].iloc[0]}")
    s = src.loc[rp["source_clip"]]
    mismatch = rp["speaker_id"].to_numpy() != s["speaker_id"].to_numpy()
    if mismatch.any():
        raise ValueError(f"{int(mismatch.sum())} replay rows have a speaker_id different from "
                         "their source clip")
    rp["src_session"] = s["session"].to_numpy()
    rp["src_kind"] = s["kind"].to_numpy()
    rp["src_prompt"] = s["prompt"].to_numpy()
    rp["group"] = rp["source_clip"]
    rp["label"] = 0
    bf["src_session"] = bf["session"]
    bf["src_kind"] = bf["kind"]
    bf["src_prompt"] = bf["prompt"]
    bf["group"] = bf["path"]
    bf["label"] = 1
    return pd.concat([bf, rp], ignore_index=True)


def _pick_dev(units: list[Any], dev_fraction: float, rng: np.random.Generator,
              what: str) -> set[Any]:
    """Seeded choice of dev units; at least one unit in dev and one in eval."""
    units = sorted(units)
    if len(units) < 2:
        raise ValueError(f"split needs >= 2 {what}, found {len(units)}")
    n_dev = _n_dev(len(units), dev_fraction)
    return {units[i] for i in rng.permutation(len(units))[:n_dev]}


def _combine(corpus: pd.DataFrame, content_dev: pd.Series, dev_devices: set[Any]) -> pd.Series:
    """Fold per row: bona fide follow their content fold; replays are kept only if the
    playback-device fold equals the content fold of their source clip, else dropped."""
    content = np.where(content_dev, "dev", "eval")
    device = np.where(corpus["device"].isin(dev_devices), "dev", "eval")
    is_rp = corpus["label"].to_numpy() == 0
    fold = np.where(is_rp & (device != content), "dropped", content)
    return pd.Series(fold, index=corpus.index, name="fold")


def unseen_device_fold(corpus: pd.DataFrame, dev_devices: set[Any],
                       dev_sessions: set[tuple[str, int]]) -> pd.Series:
    """Fold per row for a given assignment: playback devices and (speaker, session) pairs in dev."""
    key = list(zip(corpus["speaker_id"], corpus["src_session"].astype(int)))
    content_dev = pd.Series([k in dev_sessions for k in key], index=corpus.index)
    return _combine(corpus, content_dev, dev_devices)


def _n_dev(n_units: int, dev_fraction: float) -> int:
    return min(max(round(dev_fraction * n_units), 1), n_units - 1)


def unseen_device_split(corpus: pd.DataFrame, dev_fraction: float, seed: int) -> pd.Series:
    """Replays split by playback device, bona fide split by session (per speaker).

    A source clip and all its replays share a fold; replays whose device fold disagrees
    with their source clip's session fold are dropped.
    """
    rp = corpus[corpus["label"] == 0]
    dev_devices = _pick_dev(list(rp["device"].unique()), dev_fraction,
                            np.random.default_rng([seed, 0]), "playback devices")
    dev_sessions: set[tuple[str, int]] = set()
    for i, (spk, g) in enumerate(sorted(corpus.groupby("speaker_id"), key=lambda t: t[0])):
        picked = _pick_dev(list(g["src_session"].unique()), dev_fraction,
                           np.random.default_rng([seed, 1, i]), f"sessions of {spk}")
        dev_sessions |= {(spk, int(x)) for x in picked}
    return unseen_device_fold(corpus, dev_devices, dev_sessions)


def unseen_device_assignments(
    corpus: pd.DataFrame, dev_fraction: float, max_assignments: int, seed: int
) -> list[tuple[frozenset[Any], frozenset[tuple[str, int]]]]:
    """All (dev devices, dev sessions) assignments of `unseen_device_split` (same dev sizes).

    Ordered deterministically; if there are more than `max_assignments`, a seeded sample is
    kept. Used for the secondary rotation result; the configured split stays primary.
    """
    from itertools import combinations, product

    devices = sorted(corpus.loc[corpus["label"] == 0, "device"].unique())
    if len(devices) < 2:
        raise ValueError(f"split needs >= 2 playback devices, found {len(devices)}")
    dev_sets = [frozenset(c) for c in combinations(devices, _n_dev(len(devices), dev_fraction))]
    per_spk = []
    for spk, g in sorted(corpus.groupby("speaker_id"), key=lambda t: t[0]):
        sess = sorted(int(x) for x in g["src_session"].unique())
        if len(sess) < 2:
            raise ValueError(f"split needs >= 2 sessions of {spk}, found {len(sess)}")
        per_spk.append([{(spk, x) for x in c}
                        for c in combinations(sess, _n_dev(len(sess), dev_fraction))])
    out = [(d, frozenset().union(*s)) for d in dev_sets for s in product(*per_spk)]
    if len(out) > max_assignments:
        keep = np.sort(np.random.default_rng([seed, 3]).choice(len(out), max_assignments,
                                                               replace=False))
        out = [out[i] for i in keep]
    return out


def speaker_disjoint_split(corpus: pd.DataFrame, dev_fraction: float, seed: int) -> pd.Series:
    """Speakers split into dev/eval and playback devices split as well (unseen device)."""
    rp = corpus[corpus["label"] == 0]
    dev_devices = _pick_dev(list(rp["device"].unique()), dev_fraction,
                            np.random.default_rng([seed, 0]), "playback devices")
    dev_spk = _pick_dev(list(corpus["speaker_id"].unique()), dev_fraction,
                        np.random.default_rng([seed, 2]), "speakers")
    return _combine(corpus, corpus["speaker_id"].isin(dev_spk), dev_devices)


def detector_splits(corpus: pd.DataFrame, cfg: dict[str, Any], seed: int) -> dict[str, pd.Series]:
    """unseen_device always; speaker_disjoint (also device-disjoint) only in speaker_disjoint mode."""
    frac = float(cfg["antispoof"]["replay"]["dev_fraction"])
    out = {"unseen_device": unseen_device_split(corpus, frac, seed)}
    if split_info(corpus, cfg)["split_mode"] == "speaker_disjoint":
        out["speaker_disjoint"] = speaker_disjoint_split(corpus, frac, seed)
    for name, fold in out.items():
        check_no_leak(corpus, fold, name)
    return out


def check_no_leak(corpus: pd.DataFrame, fold: pd.Series, name: str = "split") -> None:
    """Raise if any source clip (content group) has kept rows in both dev and eval."""
    kept = fold != "dropped"
    n_folds = fold[kept].groupby(corpus.loc[kept, "group"]).nunique()
    if (n_folds > 1).any():
        raise AssertionError(f"{name}: {int((n_folds > 1).sum())} source clips leak across folds")


def corpus_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Recording counts per speaker and session (for checking the >= 2 sessions rule)."""
    return df.groupby(["speaker_id", "session"]).size().rename("n_recordings").reset_index()


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate the own corpus and write its manifest.")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config) if args.config else load_config()

    df, missing = load_own_manifest(cfg)
    out = Path(cfg["paths"]["manifests_dir"]) / cfg["own_corpus"]["manifest_file"]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    print(f"Recordings: {len(df)}; indexed but missing on disk: {len(missing)}")
    for p in missing:
        print(f"  missing: {p}")
    if len(df):
        summ = corpus_summary(df)
        print(summ.to_string(index=False))
        n_sess = summ.groupby("speaker_id")["session"].nunique()
        short = n_sess[n_sess < cfg["own_corpus"]["sessions_min"]]
        for spk in short.index:
            print(f"  warning: {spk} has {short[spk]} session(s), "
                  f"need {cfg['own_corpus']['sessions_min']}")
    print(f"Manifest: {out}")
    return 0 if not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
