"""Slow-attempt benchmark: aggregation only (the measurement needs the real models)."""

from __future__ import annotations

from typing import Any

from src.eval.slow_attempts import STAGES, identical_results, summarize


def row(**kw: Any) -> dict[str, Any]:
    return {"phase": "pause", "clip": "ordinary", "gap_s": 47.0, "which": "after",
            **dict.fromkeys(STAGES, 1.0), "text_length": 18, "score": 0.5, "cm_score": 1.0,
            "recognized": "123456", "swapped_in_mb": 0.0, "rss_before_mb": 900.0, "swap_used_mb": 1.0, **kw}


def test_summary_per_condition() -> None:
    out = summarize([row(latency_s=2.0, swapped_in_mb=10.0), row(latency_s=4.0), row(which="again")])
    assert [(r["which"], r["n"]) for r in out] == [("after", 2), ("again", 1)]
    assert out[0]["latency_s_median"] == 3.0 and out[0]["latency_s_max"] == 4.0
    assert out[0]["swapped_in_mb_max"] == 10


def test_identical_results() -> None:
    assert identical_results([row(), row(), row(clip="asr_loop", score=0.1)])
    assert not identical_results([row(), row(score=0.5000001)])
