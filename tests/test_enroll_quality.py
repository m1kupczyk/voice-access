"""Enrollment quality: metrics, thresholds, the API gate on every route and its log."""

from __future__ import annotations

import base64
import copy
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from src.config import load_config
from src.data.audio import process_audio
from src.eval import enroll_quality as ev
from src.eval.live_stats import enrollment_stats
from src.verification import enroll_quality as eq
from tests.test_api import Env, cfg, env, wav_bytes  # noqa: F401 - fixtures

SR = 16000


def speech(seconds: float = 20.0, hz: float = 220.0, peak: float = 0.3, noise: float = 1e-4,
           hz_end: float | None = None) -> np.ndarray:
    """Tone bursts (0.8 s) with 0.2 s pauses over faint noise; `hz_end` = second half's 'voice'."""
    t = np.arange(int(seconds * SR)) / SR
    f = np.where(t < seconds / 2, hz, hz if hz_end is None else hz_end)
    x = peak * np.sin(2 * np.pi * f * t) * ((t % 1.0) < 0.8)
    return (x + noise * np.random.default_rng(0).standard_normal(t.size)).astype(np.float32)


def wav(x: np.ndarray) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, x, SR, format="WAV", subtype="FLOAT")
    return buf.getvalue()


@pytest.fixture
def q() -> dict[str, Any]:
    return copy.deepcopy(load_config())


def embed(audio: np.ndarray) -> np.ndarray:
    hz = float(np.argmax(np.abs(np.fft.rfft(audio)))) * SR / audio.size
    return np.array([np.cos(hz / 100), np.sin(hz / 100), 0.0], dtype=np.float32)


def assess(x: np.ndarray, c: dict[str, Any]) -> eq.Quality:
    return eq.assess(x, process_audio(x, SR, c, vad=False), embed, c)


def test_good_recording(q: dict[str, Any]) -> None:
    r = assess(speech(), q)
    assert r.errors == () and r.warnings == ()
    m = r.metrics
    assert m["speech_dbfs"] == pytest.approx(20 * np.log10(0.3 / np.sqrt(2)), abs=0.5)
    assert m["clip_fraction"] == 0.0 and m["snr_db"] > 40
    assert m["consistency"] == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize(("x", "reason"), [
    (speech(10.0), eq.SPEECH_TOO_SHORT),
    (speech(peak=5e-4, noise=1e-7), eq.TOO_QUIET),
    (np.clip(speech(peak=20.0), -1, 1), eq.CLIPPING),
    (speech(peak=0.1, noise=0.07), eq.NOISY),
    (speech(hz_end=440.0), eq.MIXED_VOICES),
])
def test_faulty_recordings_are_rejected(q: dict[str, Any], x: np.ndarray, reason: str) -> None:
    assert reason in assess(x, q).errors


def test_doubtful_recording_only_warns(q: dict[str, Any]) -> None:
    r = assess(speech(peak=3e-3, noise=1e-6), q)   # speech at about -53 dBFS
    assert r.errors == () and r.warnings == (eq.TOO_QUIET,)


def test_no_voice_is_rejected(q: dict[str, Any]) -> None:
    noise = 0.1 * np.random.default_rng(0).standard_normal(20 * SR).astype(np.float32)
    assert eq.NOISY in assess(noise, q).errors
    assert assess(np.zeros(20 * SR, np.float32), q).errors == (eq.SPEECH_TOO_SHORT,)


def test_consistency_thresholds_come_from_the_stored_run() -> None:
    c = load_config()["api"]["enroll_quality"]
    path = Path(load_config()["paths"]["results_dir"]) / "enroll_quality/pre_multi1/metrics.json"
    thr = json.loads(path.read_text())["consistency"]["thresholds_from_dev"]
    assert (c["error"]["min_consistency"], c["warning"]["min_consistency"]) \
        == (thr["error"], thr["warning"])


# API

def b64(data: bytes) -> dict[str, str]:
    return {"audio_base64": base64.b64encode(data).decode()}


def test_every_route_is_checked_and_logged(env: Env) -> None:  # noqa: F811
    uid = env.enroll("spk01")
    ch = env.client.post("/auth/voice/start", json={"login": "spk01"}).json()
    env.say(ch["digits"])
    assert env.client.post(f"/auth/voice/verify?nonce={ch['nonce']}",
                           content=wav_bytes(220.0)).status_code == 200
    bad = wav(np.clip(speech(peak=20.0), -1, 1))
    c, body = env.client, b64(bad)
    calls = {
        "enroll": lambda: c.post("/enroll?name=spk02", content=bad),
        "create": lambda: c.post("/admin/users", json={"name": "spk03", "pin": "135790", **body}),
        "add_sample": lambda: c.post(f"/admin/users/{uid}/samples", json=body),
        "reenroll": lambda: c.post(f"/admin/users/{uid}/reenroll", json=body),
        "user_sample": lambda: c.post("/auth/me/enroll-requests/sample", json=body),
    }
    db = env.service.db
    template = db.get_embeddings(uid, env.service.model_name)[0].tobytes()
    for route, call in calls.items():
        r = call()
        assert r.status_code == 422, (route, r.text)
        assert r.json() == {"detail": "enrollment recording rejected", "reasons": ["clipping"]}
    assert db.count("users") == 1 and db.count("embeddings") == 1
    assert db.get_embeddings(uid, env.service.model_name)[0].tobytes() == template
    assert db.execute("SELECT COUNT(*) FROM enroll_requests").fetchone()[0] == 0
    assert int(db.get_user(uid)["voice_failures"]) == 0   # a bad recording is not a voice failure
    rows = db.list_enrollments()
    assert [(r["name"], r["route"], r["accepted"]) for r in rows] == [
        ("spk01", "enroll", 1), ("spk02", "enroll", 0), ("spk03", "enroll", 0),
        ("spk01", "add_sample", 0), ("spk01", "reenroll", 0), ("spk01", "user_sample", 0)]
    assert not any(isinstance(v, bytes) for r in rows for v in tuple(r))   # no audio, no template
    stats = env.client.get("/admin/stats").json()["enrollment"]
    assert stats == {"n_recordings": 6, "n_rejected": 5, "reasons": {"clipping": 5},
                     "warnings": {}, "n_accounts": 3, "n_accounts_without_success": 2}


def test_warning_is_returned_and_logged(env: Env) -> None:  # noqa: F811
    r = env.client.post("/enroll?name=spk01", content=wav(speech(peak=3e-3, noise=1e-6)))
    assert r.status_code == 200 and r.json()["quality_warnings"] == ["too_quiet"]
    assert env.service.db.list_enrollments()[0]["warnings"] == "too_quiet"


def test_undecodable_upload_is_logged(env: Env) -> None:  # noqa: F811
    assert env.client.post("/enroll?name=spk01", content=b"garbage").status_code == 400
    r = env.service.db.list_enrollments()[0]
    assert (r["accepted"], r["reasons"], r["speech_seconds"]) == (0, "undecodable", None)


def test_deleting_a_user_deletes_their_enrollment_log(env: Env) -> None:  # noqa: F811
    env.client.post("/enroll?name=spk01", content=b"garbage")
    uid = env.enroll("spk01")
    env.enroll("spk02")
    out = env.client.delete(f"/admin/users/{uid}").json()
    assert out["deleted"]["enroll_attempts"] == 2
    assert [r["name"] for r in env.service.db.list_enrollments()] == ["spk02"]


def test_enrollment_stats_empty() -> None:
    assert enrollment_stats([]) == {"n_recordings": 0, "n_rejected": 0, "reasons": {},
                                    "warnings": {}, "n_accounts": 0,
                                    "n_accounts_without_success": 0}


# calibration

def test_plan_is_seeded_and_speaker_disjoint() -> None:
    e = load_config()["enroll_quality_eval"]
    spk = [str(i) for i in range(20)]
    plan = ev.plan_recordings(spk, e, 1)
    assert plan == ev.plan_recordings(spk, e, 1)
    fold = {f: {x for p in plan if p["fold"] == f for x in (p["a"], p["b"]) if x}
            for f in ("dev", "eval")}
    assert not fold["dev"] & fold["eval"] and all(p["a"] != p["b"] for p in plan)


def test_thresholds_use_one_reader_dev_recordings_only() -> None:
    e = load_config()["enroll_quality_eval"]
    row = {"a": "1", "seconds": 20.0, "fraction": 0.0}
    rows = [{**row, "fold": "dev", "b": None, "consistency": 0.8 + i / 1000} for i in range(101)]
    rows += [{**row, "fold": "dev", "b": "2", "fraction": 0.5, "consistency": 0.1}]
    rows += [{**row, "fold": "eval", "b": None, "consistency": c} for c in (0.9, 0.5, None)]
    rows += [{**row, "fold": "eval", "b": "2", "fraction": 0.5, "consistency": 0.2}]
    r = ev.consistency_report(rows, {"1": "F", "2": "F"}, e, 0.95)
    assert r["thresholds_from_dev"]["error"] == pytest.approx(0.801)
    assert r["eval"]["one_voice"]["below_error"]["k"] == 1 and r["n_unscored"] == 1
    assert r["eval"]["two_voices/same_sex"]["below_error"]["rate"] == 1.0
