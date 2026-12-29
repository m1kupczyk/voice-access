"""Score snapshot: checksums, comparison and aggregate-only output (no models)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.config import load_config
from src.eval import score_snapshot as ss


def _row(path: str, kind: str = "digits", score: float = 0.5, **kw: Any) -> dict[str, Any]:
    return {"path": path, "kind": kind, "input_sha256": "x", "score": score.hex(),
            "cm_score": (2.0).hex(), "asr_text": "1 2", "recognized": "12", "digits_ok": True,
            "score_ok": True, "cm_ok": True, "accepted": True, "reject_reason": None, **kw}


def _parts(score: float = 0.5) -> dict[str, list[dict[str, Any]]]:
    return {"asr": [{"template_sha256": "t"}, _row("spk01/s1/a.wav", score=score)],
            "scores": [{"template_sha256": "t"}, _row("spk01/s1/b.wav", "replay")]}


def test_compare_detects_the_smallest_change() -> None:
    assert ss.compare(_parts(), _parts())["identical"]
    out = ss.compare(_parts(), _parts(0.5 + 2**-53))
    assert not out["identical"]
    assert out["n_clips_different"] == {"inputs": 0, "speaker_scores": 1, "cm_scores": 0,
                                        "digits": 0, "decisions": 0}
    assert out["max_abs_diff"]["speaker_score"] == 2**-53


def test_compare_needs_the_same_clips_and_template() -> None:
    fewer = _parts()
    fewer["scores"] = fewer["scores"][:1]
    assert not ss.compare(_parts(), fewer)["identical"]
    other = _parts()
    other["asr"][0] = {"template_sha256": "u"}
    assert not ss.compare(_parts(), other)["identical"]


def test_report_has_no_per_clip_values(tmp_path: Path) -> None:
    cfg = copy.deepcopy(load_config())
    cfg["paths"]["results_dir"] = str(tmp_path / "results")
    cfg["score_snapshot"]["local_dir"] = str(tmp_path / "local")
    for run in ("before", "after"):
        for part, rows in _parts().items():
            f = tmp_path / "local" / run / f"{part}.json"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(rows))
    ss.report(cfg, "before", None)
    m = ss.report(cfg, "after", "before")
    assert m["comparison"]["identical"] and m["n_clips"] == 2
    assert m["counts"]["asr/digits"] == {"n": 1, "score_ok": 1, "cm_ok": 1, "digits_ok": 1,
                                         "accepted": 1}
    text = (tmp_path / "results/regression/after/metrics.json").read_text()
    assert ".wav" not in text and "0x1" not in text


def test_asr_part_is_live_digits_and_a_seeded_sample(tmp_path: Path) -> None:
    rows = [{"session": "1", "kind": "digits", "prompt": "12", "device": "laptop_mic",
             "path": f"d{i}.wav", "distance": "", "source_clip": ""} for i in range(6)]
    rows += [{"session": "1", "kind": "replay", "prompt": "12", "device": "phone",
              "path": f"r{i}.wav", "distance": "20", "source_clip": f"d{i}.wav"} for i in range(6)]
    cfg = copy.deepcopy(load_config())
    cfg["paths"]["own_root"] = str(tmp_path)
    cfg["score_snapshot"]["asr_replays_per_set"] = 2
    pd.DataFrame(rows).to_csv(tmp_path / cfg["own_corpus"]["index_file"], index=False)
    a, b = ss.load_clips(cfg), ss.load_clips(cfg)
    assert a.equals(b)
    assert (a[a["kind"] == "digits"]["part"] == "asr").all()
    assert (a[a["kind"] == "replay"]["part"] == "asr").sum() == 2


@pytest.mark.requires_assets
def test_upload_encoding_is_deterministic() -> None:
    cfg = load_config()
    clip = Path(cfg["paths"]["own_root"]) / "spk01/s1/digits_01.wav"
    if not clip.is_file():
        pytest.skip("own corpus not present")
    assert ss.encode_upload(clip, cfg) == ss.encode_upload(clip, cfg)
