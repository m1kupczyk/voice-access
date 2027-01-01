"""Warning counts of the replay check and the separate check of missing starts (made-up voices)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import yaml

from src.config import load_config
from src.eval import replay_check_stats as stats
from tests.test_record_replay import SR
from tests.test_replay_check import NAMES, START, replayed, silenced, voice

EDGE = load_config()["own_corpus"]["recording"]["edge"]


def test_start_drop_needs_no_replay_check() -> None:
    x = voice(0)
    assert abs(stats.start_drop_db(x, replayed(x), SR, EDGE, 0.05)) < 10
    assert stats.start_drop_db(x, replayed(silenced(x, START + 0.15)), SR, EDGE, 0.05) < -20
    assert stats.start_drop_db(np.zeros(SR), replayed(x), SR, EDGE, 0.05) is None


def test_every_message_has_a_kind() -> None:
    assert stats.warning_kind("WRONG CLIP? This sounds like a, not b") == "wrong_clip"
    assert stats.warning_kind("the END of the speech in a is missing") == "end_missing"
    with pytest.raises(ValueError, match="unknown warning"):
        stats.warning_kind("something else")


@pytest.fixture
def corpus(tmp_path: Path) -> dict[str, Any]:
    """Two sources; phone replays are whole, one speaker replay is cut, one is the wrong clip."""
    cfg = copy.deepcopy(load_config())
    root = tmp_path / "own"
    cfg["paths"].update(own_root=str(root), results_dir=str(tmp_path / "results"))
    a, b = voice(0), voice(1)
    base = {"speaker_id": "spk01", "session": "1", "date": "2026-01-01", "prompt": "1234"}
    rows = []

    def add(name: str, wav: np.ndarray, **kw: str) -> None:
        path = root / "spk01" / "s1" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, wav, SR)
        rows.append({**base, "path": f"spk01/s1/{name}", "distance": "", "source_clip": "", **kw})

    for name, x in zip(NAMES, (a, b), strict=False):
        add(name, x, kind="digits", device="laptop_mic")
    for device, takes in {"phone": (replayed(a), replayed(b)),
                          "bt_speaker": (replayed(silenced(a, START + 0.2)), replayed(a))}.items():
        for n, (wav, src) in enumerate(zip(takes, NAMES, strict=False), 1):
            add(f"replay_{device}_20_{n:02d}.wav", wav, kind="replay", device=device, distance="20",
                source_clip=f"spk01/s1/{src}")
    pd.DataFrame(rows).to_csv(root / cfg["own_corpus"]["index_file"], index=False)
    return cfg


def test_run_stores_aggregates_only(corpus: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    before = {p: p.read_bytes() for p in Path(corpus["paths"]["own_root"]).rglob("*") if p.is_file()}
    monkeypatch.setattr(stats, "load_config", lambda: corpus)
    assert stats.main(["--run-id", "t"]) == 0
    run = Path(corpus["paths"]["results_dir"]) / "replay_check" / "t"
    assert {p.name for p in run.iterdir()} == {"metrics.json", "config.yaml", "run_info.json"}
    assert yaml.safe_load((run / "config.yaml").read_text())["seed"] == corpus["seed"]
    text = (run / "metrics.json").read_text()
    assert ".wav" not in text and "spk01" not in text
    m = json.loads(text)
    speaker, phone = m["warnings"]["by_device_distance"]
    assert (speaker["device"], speaker["distance_cm"], speaker["n_replays"]) == ("bt_speaker", 20, 2)
    assert (speaker["n_with_warning"], speaker["start_missing"], speaker["wrong_clip"]) == (2, 1, 1)
    assert (phone["n_replays"], phone["n_with_warning"]) == (2, 0)
    v = m["verification"]
    assert v["replays_with_start_warning"]["start_drop_db"]["max"] < -20
    assert v["replays_without_warning"]["phone"]["n_as_low_as_warned"] == 0
    assert before == {p: p.read_bytes() for p in Path(corpus["paths"]["own_root"]).rglob("*")
                      if p.is_file()}
