"""Freeze the system under test before a recording series and check it during the series.

`python -m src.data.freeze --series multi1` writes freeze.json (git commit, checksums of code,
config, models and the web build, thresholds, package versions) and a copy of config.yaml to
own_corpus.series.<id>.freeze_dir. It refuses until `start_approved` is true, if tracked system
files are modified, or if thresholds or the replay model differ from the `frozen` values that the
analysis plan names. The recorders and src.eval.live_log call `check_freeze` at every start.

`--check` only compares the current state with the stored freeze.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import shutil
import subprocess
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from src.config import DEFAULT_CONFIG_PATH, load_config
from src.data.own import series_config
from src.repro import REPO_ROOT, git_commit_hash, git_dirty_files

SYSTEM_PATHS = ("src", "frontend", "config.yaml", "requirements.lock.txt")  # tracked, at HEAD
PACKAGES = ("torch", "torchaudio", "speechbrain", "openai-whisper", "numpy", "scipy", "librosa",
            "soundfile", "sounddevice", "fastapi", "cryptography")
FREEZE_FILE = "freeze.json"


def sha256_file(path: Path) -> str:
    """SHA-256 of one file, read in blocks."""
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha256_tree(root: Path) -> str:
    """SHA-256 over relative names and contents of all files under `root`."""
    h = hashlib.sha256()
    for p in sorted(q for q in root.rglob("*") if q.is_file()):
        h.update(f"{p.relative_to(root)}:{sha256_file(p)}\n".encode())
    return h.hexdigest()


def git_objects(repo: Path = REPO_ROOT) -> dict[str, str]:
    """Git object id at HEAD of every path in SYSTEM_PATHS (unchanged by commits elsewhere)."""
    out = subprocess.run(["git", "rev-parse", *(f"HEAD:{p}" for p in SYSTEM_PATHS)], cwd=repo,
                         capture_output=True, text=True, check=True)
    return dict(zip(SYSTEM_PATHS, out.stdout.split(), strict=True))


def whisper_file(cfg: dict[str, Any]) -> Path:
    """Local checkpoint of asr.model as downloaded by openai-whisper."""
    return Path.home() / ".cache" / "whisper" / f"{cfg['asr']['model']}.pt"


def system_state(cfg: dict[str, Any]) -> dict[str, Any]:
    """Everything that must stay the same during a series."""
    from src.api.service import load_threshold

    r = cfg["api"]["replay"]
    if not r["enabled"]:
        raise ValueError("api.replay.enabled must be true for the series")
    run = Path(r["model_path"])
    run = run if run.is_dir() else run.parent
    with open(run / "metrics.json", encoding="utf-8") as f:
        cm = json.load(f)["splits"][r["split"]]["detectors"][r["detector"]]
    cm_thr = cm["threshold"] if r["threshold"] is None else r["threshold"]
    ecapa = Path(cfg["ecapa"]["savedir"])
    dist = Path(cfg["api"]["frontend_dist"])
    for p in (whisper_file(cfg), ecapa, dist):
        if not p.exists():
            raise ValueError(f"missing: {p.name}")
    return {
        "code": git_objects(),
        "speaker_threshold": float(load_threshold(cfg)[0]), "cm_threshold": float(cm_thr),
        "sha256": {
            "cm_model": sha256_file(run / cm["model_path"]),
            "threshold_file": sha256_file(Path(cfg["api"]["threshold_file"])),
            "ecapa": sha256_tree(ecapa), "whisper": sha256_file(whisper_file(cfg)),
            "frontend_dist": sha256_tree(dist)},
        "python": platform.python_version(),
        "packages": {p: metadata.version(p) for p in PACKAGES},
    }


def plan_errors(state: dict[str, Any], frozen: dict[str, Any]) -> list[str]:
    """Differences between the current system and the values named in the analysis plan."""
    out = [k for k in ("speaker_threshold", "cm_threshold")
           if not math.isclose(state[k], float(frozen[k]), rel_tol=0, abs_tol=1e-9)]
    if state["sha256"]["cm_model"] != frozen["cm_model_sha256"]:
        out.append("cm_model_sha256")
    return out


def diff_keys(a: Any, b: Any, prefix: str = "") -> list[str]:
    """Dotted keys whose values differ between two nested dicts."""
    if isinstance(a, dict) and isinstance(b, dict):
        return [k for key in sorted(set(a) | set(b))
                for k in diff_keys(a.get(key), b.get(key), f"{prefix}{key}.")]
    return [] if a == b else [prefix.rstrip(".")]


def dirty_system_files() -> list[str]:
    """Modified tracked files under SYSTEM_PATHS."""
    return [f for f in git_dirty_files() if f.split("/")[0] in SYSTEM_PATHS]


def write_freeze(cfg: dict[str, Any], config_path: str | Path = DEFAULT_CONFIG_PATH) -> Path:
    """Write the freeze of the active series; raises ValueError if a precondition fails."""
    s = cfg["own_corpus"]["active_series"]
    if not s["start_approved"]:
        raise ValueError("start_approved is false: finish the start conditions in "
                         "RECORDING_PROTOCOL.md first")
    if dirty := dirty_system_files():
        raise ValueError(f"uncommitted system files: {dirty}")
    state = system_state(cfg)
    if bad := plan_errors(state, s["frozen"]):
        raise ValueError(f"system differs from the analysis plan: {bad}")
    out = Path(s["freeze_dir"])
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(config_path, out / "config.yaml")
    with open(out / FREEZE_FILE, "w", encoding="utf-8") as f:
        json.dump({"series": s["id"], "frozen_at": datetime.now(UTC).isoformat(timespec="seconds"),
                   "git_commit": git_commit_hash(), "state": state}, f, indent=2)
    return out / FREEZE_FILE


def check_freeze(cfg: dict[str, Any]) -> None:
    """Raise ValueError if the active series has no freeze or the system changed since."""
    s = cfg["own_corpus"]["active_series"]
    path = Path(s["freeze_dir"]) / FREEZE_FILE
    if not path.is_file():
        raise ValueError(f"no freeze of series {s['id']}: run python -m src.data.freeze "
                         f"--series {s['id']} (start conditions in RECORDING_PROTOCOL.md)")
    with open(path, encoding="utf-8") as f:
        frozen = json.load(f)["state"]
    changed = diff_keys(frozen, system_state(cfg)) + dirty_system_files()
    if changed:
        raise ValueError(f"system changed since the freeze: {changed}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Freeze or check the system of a recording series.")
    ap.add_argument("--series", required=True)
    ap.add_argument("--check", action="store_true", help="compare with the stored freeze only")
    ap.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="e.g. a rehearsal config")
    args = ap.parse_args(argv)
    try:
        cfg = series_config(load_config(args.config), args.series)
        if args.check:
            check_freeze(cfg)
            print("System unchanged since the freeze.")
        else:
            print(f"Freeze: {write_freeze(cfg, args.config)}")
    except (ValueError, FileExistsError) as e:
        print(f"freeze: {e}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
