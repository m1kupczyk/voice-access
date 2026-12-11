"""Stage 5 tests on synthetic audio: LFCC, replay detectors, own-corpus splits, split mode."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest
from scipy.signal import butter, fftconvolve, sosfilt
from sklearn.svm import SVC

from src.antispoof.replay import (
    GmmPairDetector,
    ReplayDetector,
    SvmDetector,
    load_detector,
    load_from_run,
    make_detector,
    out_of_fold_scores,
    utterance_stats,
)
from src.challenge.asr import WhisperASR
from src.challenge.pipeline import ChallengePipeline, cm_accepts, decide
from src.config import load_config
from src.data.audio import speech_level_snr
from src.data.own import (
    check_no_leak,
    detector_splits,
    load_own_manifest,
    replay_corpus,
    speaker_disjoint_split,
    split_info,
    split_mode,
    unseen_device_split,
)
from src.eval.metrics import compute_eer
from src.features.lfcc import extract_lfcc, feature_dim, linear_filterbank

SR = 16000
# Synthetic playback devices: band limits (Hz) of the loudspeaker + room.
DEVICES = {"phone": (400.0, 3000.0), "laptop": (250.0, 5000.0), "bt_speaker": (150.0, 4000.0)}


@pytest.fixture(scope="module")
def cfg() -> dict[str, Any]:
    c = copy.deepcopy(load_config())
    c["antispoof"]["replay"]["gmm"].update(n_components=4, max_iter=50, max_frames_per_utt=200)
    return c


# --------------------------------------------------------------------------- synthetic audio
def voice(rng: np.random.Generator, seconds: float = 1.0) -> np.ndarray:
    """Bona fide stand-in: broadband harmonic stack with random f0 plus a noise component."""
    t = np.arange(int(SR * seconds)) / SR
    f0 = rng.uniform(100.0, 220.0)
    x = sum(np.sin(2 * np.pi * f0 * k * t + rng.uniform(0, 2 * np.pi)) / k
            for k in range(1, int(7000 / f0)))
    x = x * (1 + 0.3 * np.sin(2 * np.pi * rng.uniform(2, 5) * t))
    x = x + 0.05 * rng.standard_normal(t.size)
    return (0.9 * x / np.abs(x).max()).astype(np.float32)


def replay(x: np.ndarray, device: str, rng: np.random.Generator) -> np.ndarray:
    """Replay stand-in: band-pass (loudspeaker), reverb (room) and additive noise."""
    lo, hi = DEVICES[device]
    y = sosfilt(butter(4, [lo, hi], btype="band", fs=SR, output="sos"), x)
    n = int(0.15 * SR)
    ir = 0.3 * rng.standard_normal(n) * np.exp(-np.arange(n) / (0.03 * SR))
    ir[0] = 1.0
    y = fftconvolve(y, ir)[: x.size] + 0.005 * rng.standard_normal(x.size)
    return (0.9 * y / np.abs(y).max()).astype(np.float32)


def dataset(cfg: dict[str, Any], devices: list[str], n: int, seed: int
            ) -> tuple[list[np.ndarray], np.ndarray]:
    """n bona fide clips and their replays through each device -> (LFCC list, labels)."""
    rng = np.random.default_rng(seed)
    det = SvmDetector(cfg)
    feats, labels = [], []
    for _ in range(n):
        x = voice(rng)
        feats.append(det.features(x))
        labels.append(1)
        for d in devices:
            feats.append(det.features(replay(x, d, rng)))
            labels.append(0)
    return feats, np.array(labels)


# --------------------------------------------------------------------------- LFCC
def test_lfcc_shape_and_dim(cfg: dict[str, Any]) -> None:
    x = voice(np.random.default_rng(0))
    f = extract_lfcc(x, cfg)
    c = cfg["features"]["lfcc"]
    assert feature_dim(cfg) == int(c["n_lfcc"]) * 3
    assert f.shape == (1 + x.size // int(SR * c["hop_ms"] / 1000), feature_dim(cfg))
    assert f.dtype == np.float32 and np.isfinite(f).all()
    assert np.array_equal(f, extract_lfcc(x, cfg))
    assert extract_lfcc(np.zeros(10, np.float32), cfg).shape == (0, feature_dim(cfg))


def test_lfcc_no_deltas(cfg: dict[str, Any]) -> None:
    c = copy.deepcopy(cfg)
    c["features"]["lfcc"]["deltas"] = False
    assert extract_lfcc(voice(np.random.default_rng(0)), c).shape[1] == c["features"]["lfcc"]["n_lfcc"]


def test_lfcc_drop_c0(cfg: dict[str, Any]) -> None:
    x = voice(np.random.default_rng(0))
    n = int(cfg["features"]["lfcc"]["n_lfcc"])
    full = extract_lfcc(x, cfg)
    c = copy.deepcopy(cfg)
    c["features"]["lfcc"]["drop_c0"] = True
    f = extract_lfcc(x, c)
    assert feature_dim(c) == (n - 1) * 3 == f.shape[1]
    keep = [j for j in range(3 * n) if j % n != 0]   # c0, delta c0, delta-delta c0 removed
    np.testing.assert_allclose(f, full[:, keep], rtol=1e-5, atol=1e-5)
    # Level invariance: a gain only shifts c0 (no CMVN), so the remaining coefficients stay.
    np.testing.assert_allclose(extract_lfcc(0.1 * x, c), f, rtol=1e-3, atol=1e-2)
    assert not np.allclose(extract_lfcc(0.1 * x, cfg)[:, 0], full[:, 0], atol=1.0)
    del c["features"]["lfcc"]["drop_c0"]             # models saved before the key: c0 kept
    assert np.array_equal(extract_lfcc(x, c), full)


def test_speech_level_snr() -> None:
    cfg = load_config()
    v, eps = cfg["audio"]["vad"], float(cfg["audio"]["eps"])
    rng = np.random.default_rng(0)
    noise = 0.001 * rng.standard_normal(SR).astype(np.float32)
    tone = 0.1 * np.sin(2 * np.pi * 300 * np.arange(SR) / SR).astype(np.float32)
    x = np.concatenate([noise, tone + noise[: SR], noise])
    speech, floor, snr = speech_level_snr(x, SR, v, eps, 10.0)
    assert speech == pytest.approx(10 * np.log10(0.1 ** 2 / 2), abs=0.5)
    assert floor == pytest.approx(-60.0, abs=1.0)
    assert snr == pytest.approx(speech - floor)
    assert np.isnan(speech_level_snr(np.zeros(10, np.float32), SR, v, eps, 10.0)[0])


def test_linear_filterbank() -> None:
    fb = linear_filterbank(SR, 512, 20, 0.0, SR / 2)
    assert fb.shape == (20, 257) and fb.min() >= 0 and fb.max() <= 1
    peaks = fb.argmax(1)
    assert np.ptp(np.diff(peaks)) <= 1            # centres equally spaced (in bins)
    sums = fb.sum(1)
    assert sums.max() / sums.min() < 1.1           # equal-width triangles
    with pytest.raises(ValueError):
        linear_filterbank(SR, 512, 20, 0.0, SR)


def test_lfcc_sees_band_limitation(cfg: dict[str, Any]) -> None:
    """High-order log filterbank energy drops after band-pass: visible in the cepstrum."""
    rng = np.random.default_rng(1)
    x = voice(rng)
    a, b = extract_lfcc(x, cfg).mean(0), extract_lfcc(replay(x, "phone", rng), cfg).mean(0)
    assert np.linalg.norm(a - b) > 1.0


# --------------------------------------------------------------------------- detectors
@pytest.mark.parametrize("name", ["gmm", "svm"])
def test_detector_unseen_device(cfg: dict[str, Any], name: str) -> None:
    tr_f, tr_y = dataset(cfg, ["phone", "laptop"], 8, seed=10)
    te_f, te_y = dataset(cfg, ["bt_speaker"], 8, seed=11)
    det = make_detector(name, cfg).fit(tr_f, tr_y)
    s = np.array([det.score_features(f) for f in te_f])
    assert compute_eer(te_y, s) <= 0.2
    assert s[te_y == 1].mean() > s[te_y == 0].mean()   # higher = bona fide


@pytest.mark.parametrize("name", ["gmm", "svm"])
def test_detector_save_load(cfg: dict[str, Any], name: str, tmp_path: Path) -> None:
    f, y = dataset(cfg, ["phone"], 6, seed=3)
    det = make_detector(name, cfg).fit(f, y)
    path = tmp_path / f"{name}.npz"
    det.save(path)
    other = copy.deepcopy(cfg)
    other["features"]["lfcc"]["n_lfcc"] = 13           # ignored: features follow the saved model
    loaded = load_detector(path, other)
    assert type(loaded) is type(det)
    x = voice(np.random.default_rng(5))
    assert loaded.score(x) == pytest.approx(det.score(x), rel=1e-12, abs=1e-12)
    with np.load(path, allow_pickle=False) as z:
        assert set(z.files) >= {"kind", "feature_config"}


def test_svm_matches_sklearn(cfg: dict[str, Any]) -> None:
    f, y = dataset(cfg, ["phone", "laptop"], 5, seed=4)
    det = SvmDetector(cfg).fit(f, y)
    st = det.state
    x = (np.stack([utterance_stats(v) for v in f]) - st["mu"]) / st["sd"]
    s = cfg["antispoof"]["replay"]["svm"]
    ref = SVC(kernel=s["kernel"], C=float(s["C"]), gamma=float(st["gamma"]),
              class_weight=s["class_weight"]).fit(x, y)
    ours = np.array([det.score_features(v) for v in f])
    assert np.allclose(ours, ref.decision_function(x), atol=1e-8)


def test_detector_needs_both_classes(cfg: dict[str, Any]) -> None:
    f, y = dataset(cfg, ["phone"], 3, seed=2)
    for name in ("gmm", "svm"):
        with pytest.raises(ValueError):
            make_detector(name, cfg).fit(f, np.ones_like(y))
    with pytest.raises(ValueError):
        make_detector("cqcc", cfg)


def test_gmm_score_is_frame_llr(cfg: dict[str, Any]) -> None:
    f, y = dataset(cfg, ["phone"], 4, seed=6)
    det = GmmPairDetector(cfg).fit(f, y)
    one = det.score_features(f[0])
    assert det.score_features(np.concatenate([f[0], f[0]])) == pytest.approx(one, rel=1e-9)


class _GroupProbe(ReplayDetector):
    """Feature value = clip id; score 1 if the clip's group was seen in training."""

    name = "probe"
    groups: ClassVar[dict[int, str]] = {}

    def fit(self, feats, labels):
        self.seen = {self.groups[int(f[0, 0])] for f in feats}
        return self

    def score_features(self, feats: np.ndarray) -> float:
        return float(self.groups[int(feats[0, 0])] in self.seen)

    def _state(self):
        return {}

    def _set_state(self, z) -> None:
        pass


def test_out_of_fold_scores_no_group_leak(cfg: dict[str, Any]) -> None:
    groups = [f"src{i // 3}" for i in range(30)]          # source clip + 2 replays per group
    labels = [1 if i % 3 == 0 else 0 for i in range(30)]
    _GroupProbe.groups = dict(enumerate(groups))
    feats = [np.full((2, 1), i, dtype=np.float32) for i in range(30)]
    oof = out_of_fold_scores(lambda: _GroupProbe(cfg), feats, labels, groups, 5, seed=0)
    assert (oof == 0).all()


def test_load_from_run(cfg: dict[str, Any], tmp_path: Path) -> None:
    f, y = dataset(cfg, ["phone"], 5, seed=8)
    det = SvmDetector(cfg).fit(f, y)
    (tmp_path / "models").mkdir()
    det.save(tmp_path / "models" / "unseen_device_svm.npz")
    metrics = {"splits": {"unseen_device": {"detectors": {"svm": {
        "model_path": "models/unseen_device_svm.npz", "threshold": 0.25}}}}}
    (tmp_path / "metrics.json").write_text(json.dumps(metrics))
    for target in (tmp_path, tmp_path / "metrics.json"):
        loaded, thr, block = load_from_run(target, "unseen_device", "svm", cfg)
        assert thr == 0.25 and block["model_path"].endswith(".npz")
        x = voice(np.random.default_rng(9))
        assert loaded.score(x) == pytest.approx(det.score(x))
    with pytest.raises(KeyError):
        load_from_run(tmp_path, "speaker_disjoint", "svm", cfg)
    with pytest.raises(FileNotFoundError):
        load_from_run(tmp_path / "nope", "unseen_device", "svm", cfg)


# --------------------------------------------------------------------------- pipeline
def test_decide_with_cm() -> None:
    assert decide("1234", "1234", 0.9, 0.5).cm_ok and decide("1234", "1234", 0.9, 0.5).accepted
    d = decide("1234", "1234", 0.9, 0.5, cm_score=-1.0, cm_threshold=0.0)
    assert not d.cm_ok and not d.accepted and d.digits_ok and d.score_ok and d.cm_score == -1.0
    assert decide("1234", "1234", 0.9, 0.5, cm_score=0.0, cm_threshold=0.0).accepted
    assert cm_accepts(None, None)
    with pytest.raises(ValueError):
        cm_accepts(1.0, None)


def test_pipeline_with_cm(cfg: dict[str, Any]) -> None:
    class Emb:
        def embed(self, audio: np.ndarray) -> np.ndarray:
            return np.array([1.0, 0.0])

    class CM:
        value = 1.0

        def score(self, audio: np.ndarray) -> float:
            return self.value

    cm = CM()
    asr = WhisperASR(cfg, transcriber=lambda audio: "jeden dwa trzy cztery")
    pipe = ChallengePipeline(Emb(), asr, 0.5, replay=cm, replay_threshold=0.0)
    audio, tpl = np.zeros(SR, np.float32), np.array([1.0, 0.0])
    assert pipe.verify(audio, "1234", tpl).accepted
    cm.value = -1.0
    d = pipe.verify(audio, "1234", tpl)
    assert not d.accepted and not d.cm_ok
    assert ChallengePipeline(Emb(), asr, 0.5).verify(audio, "1234", tpl).accepted


# --------------------------------------------------------------------------- splits
def own_manifest(n_speakers: int, n_sessions: int = 2, n_digits: int = 3,
                 devices: tuple[str, ...] = ("phone", "laptop", "bt_speaker"),
                 distances: tuple[str, ...] = ("0.5", "1.0")) -> pd.DataFrame:
    """Manifest in the load_own_manifest format (absolute paths), no audio."""
    rows = []
    for s in range(1, n_speakers + 1):
        spk = f"spk{s:02d}"
        for sess in range(1, n_sessions + 1):
            base = f"/own/{spk}/s{sess}"
            rows.append({"speaker_id": spk, "session": sess, "kind": "free", "prompt": "",
                             "device": "laptop_mic", "path": f"{base}/free_01.wav", "distance": "",
                             "source_clip": ""})
            for n in range(1, n_digits + 1):
                src = f"{base}/digits_{n:02d}.wav"
                rows.append({"speaker_id": spk, "session": sess, "kind": "digits", "prompt": "1234",
                                 "device": "laptop_mic", "path": src, "distance": "", "source_clip": ""})
                for d in devices:
                    for dist in distances:
                        rows.append({"speaker_id": spk, "session": sess, "kind": "replay", "prompt": "",
                                         "device": d, "distance": dist, "source_clip": src,
                                         "path": f"{base}/replay_{d}_{dist}_{n:02d}.wav"})
    return pd.DataFrame(rows)


def _assert_valid_split(corpus: pd.DataFrame, fold: pd.Series) -> None:
    check_no_leak(corpus, fold)
    kept = fold != "dropped"
    assert set(fold[kept]) == {"dev", "eval"}
    assert (fold[corpus["label"] == 1] != "dropped").all()       # only replays are dropped
    src_fold = dict(zip(corpus.loc[corpus["label"] == 1, "path"], fold[corpus["label"] == 1]))
    rp = corpus["label"] == 0
    for g, f in zip(corpus.loc[rp & kept, "group"], fold[rp & kept]):
        assert src_fold[g] == f                                     # replay with its source
    dev_dev = set(corpus.loc[rp & (fold == "dev"), "device"])
    eval_dev = set(corpus.loc[rp & (fold == "eval"), "device"])
    assert dev_dev and eval_dev and not dev_dev & eval_dev         # unseen device
    for f in ("dev", "eval"):
        assert set(corpus.loc[fold == f, "label"]) == {0, 1}


@pytest.mark.parametrize("n_speakers", [1, 2, 4])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_unseen_device_split(n_speakers: int, seed: int) -> None:
    corpus = replay_corpus(own_manifest(n_speakers), ["free", "digits"])
    fold = unseen_device_split(corpus, 0.5, seed)
    _assert_valid_split(corpus, fold)
    bf = corpus["label"] == 1
    sess = corpus.loc[bf].assign(fold=fold[bf]).groupby(["speaker_id", "session"])["fold"]
    assert (sess.nunique() == 1).all()                             # bona fide split by session
    per_spk = corpus.loc[bf].assign(fold=fold[bf]).groupby("speaker_id")["fold"].nunique()
    assert (per_spk == 2).all()                                    # every speaker in dev and eval
    assert fold.equals(unseen_device_split(corpus, 0.5, seed))     # seeded


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_speaker_disjoint_split(seed: int) -> None:
    corpus = replay_corpus(own_manifest(4), ["free", "digits"])
    fold = speaker_disjoint_split(corpus, 0.5, seed)
    _assert_valid_split(corpus, fold)
    kept = fold != "dropped"
    spk = corpus[kept].assign(fold=fold[kept]).groupby("speaker_id")["fold"].nunique()
    assert (spk == 1).all()


def test_check_no_leak_detects_leak() -> None:
    corpus = replay_corpus(own_manifest(1), ["free", "digits"])
    fold = pd.Series("dev", index=corpus.index)
    fold[corpus.index[corpus["label"] == 0][0]] = "eval"
    with pytest.raises(AssertionError):
        check_no_leak(corpus, fold)


def test_split_needs_devices_and_sessions() -> None:
    with pytest.raises(ValueError, match="playback devices"):
        unseen_device_split(replay_corpus(own_manifest(1, devices=("phone",)), ["digits"]), 0.5, 0)
    with pytest.raises(ValueError, match="sessions"):
        unseen_device_split(replay_corpus(own_manifest(1, n_sessions=1), ["digits"]), 0.5, 0)


def test_split_mode(cfg: dict[str, Any]) -> None:
    assert cfg["own_corpus"]["min_speakers_disjoint"] == 3
    assert [split_mode(n, cfg) for n in (1, 2, 3, 5)] == [
        "single_speaker", "single_speaker", "speaker_disjoint", "speaker_disjoint"]
    assert split_info(own_manifest(2), cfg) == {"split_mode": "single_speaker", "n_speakers": 2}


@pytest.mark.parametrize("n_speakers,expected", [
    (1, {"unseen_device"}), (2, {"unseen_device"}), (3, {"unseen_device", "speaker_disjoint"}),
])
def test_detector_splits_by_mode(cfg: dict[str, Any], n_speakers: int, expected: set[str]) -> None:
    corpus = replay_corpus(own_manifest(n_speakers), cfg["antispoof"]["replay"]["bonafide_kinds"])
    splits = detector_splits(corpus, cfg, seed=0)
    assert set(splits) == expected
    for fold in splits.values():
        _assert_valid_split(corpus, fold)


def test_replay_corpus_validation() -> None:
    df = own_manifest(1)
    corpus = replay_corpus(df, ["digits"])
    assert set(corpus["kind"]) == {"digits", "replay"}
    rp = corpus[corpus["label"] == 0]
    assert (rp["group"] == rp["source_clip"]).all() and (rp["src_kind"] == "digits").all()
    with pytest.raises(ValueError, match="replay"):
        replay_corpus(df[df["kind"] != "replay"], ["digits"])
    bad = df.copy()
    bad.loc[bad["kind"] == "replay", "source_clip"] = "/own/none.wav"
    with pytest.raises(ValueError, match="source_clip"):
        replay_corpus(bad, ["digits"])
    bad = df.copy()
    bad.loc[bad.index[bad["kind"] == "replay"][0], "speaker_id"] = "spk99"
    with pytest.raises(ValueError, match="speaker_id"):
        replay_corpus(bad, ["digits"])


def test_load_own_manifest_columns(cfg: dict[str, Any], tmp_path: Path) -> None:
    c = copy.deepcopy(cfg)
    c["paths"]["own_root"] = str(tmp_path)
    for rel in ("spk01/s1/digits_01.wav", "spk01/s1/replay_01.wav"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).touch()
    idx = tmp_path / c["own_corpus"]["index_file"]
    idx.write_text("speaker_id,session,date,kind,prompt,device,path\n"
                   "spk01,1,2026-12-01,digits,1234,laptop_mic,spk01/s1/digits_01.wav\n")
    df, _ = load_own_manifest(c)                                   # older index: no replay columns
    assert (df["distance"] == "").all() and (df["source_clip"] == "").all()
    idx.write_text("speaker_id,session,date,kind,prompt,device,path,distance,source_clip\n"
                   "spk01,1,2026-12-01,digits,1234,laptop_mic,spk01/s1/digits_01.wav,,\n"
                   "spk01,1,2026-12-02,replay,,phone,spk01/s1/replay_01.wav,0.5,"
                   "spk01/s1/digits_01.wav\n")
    df, _ = load_own_manifest(c)
    rp = df[df["kind"] == "replay"].iloc[0]
    assert rp["source_clip"] == df.loc[df["kind"] == "digits", "path"].iloc[0]
    assert rp["distance"] == "0.5"


# --------------------------------------------------------------------------- CLIs without data
@pytest.mark.parametrize("module", ["run_replay", "run_system"])
def test_cli_exits_without_data(cfg: dict[str, Any], tmp_path: Path, module: str) -> None:
    import importlib

    c = copy.deepcopy(cfg)
    c["paths"].update(own_root=str(tmp_path / "own"), results_dir=str(tmp_path / "results"))
    mod = importlib.import_module(f"src.eval.{module}")
    with pytest.raises(SystemExit) as e:
        if module == "run_replay":
            mod.run(c, ["gmm", "svm"], None)
        else:
            mod.run(c, str(tmp_path / "replay_run"), "unseen_device", "svm", None, None)
    assert "own corpus is empty" in str(e.value)
    assert not (tmp_path / "results").exists()


# --------------------------------------------------------------------------- confound controls
def test_cm_preprocessing_matches_api(cfg: dict[str, Any], tmp_path: Path) -> None:
    """run_replay and the API feed the CM identical audio; VAD is applied once, by the CM."""
    import io

    import soundfile as sf

    from src.api.service import decode_audio
    from src.eval.run_replay import load_clip

    rng = np.random.default_rng(5)
    x = np.concatenate([np.zeros(SR // 2, np.float32), 0.5 * voice(rng),
                        np.zeros(SR // 2, np.float32)])
    path = tmp_path / "clip.wav"
    sf.write(path, x, SR, subtype="FLOAT")
    buf = io.BytesIO()
    sf.write(buf, x, SR, format="WAV", subtype="FLOAT")
    offline, api = load_clip(str(path), cfg), decode_audio(buf.getvalue(), cfg)
    assert np.array_equal(offline, api)
    assert offline.size == x.size                      # loader does not trim (ecapa.vad false)
    det = make_detector("svm", cfg)
    f = det.features(offline)
    assert np.array_equal(f, det.features(api))
    assert f.shape[0] < extract_lfcc(offline, cfg).shape[0]   # CM VAD trims the silence once


def test_cm_score_offline_equals_api(cfg: dict[str, Any], tmp_path: Path) -> None:
    """Same WAV -> same CM score via run_replay (run config) and the API (served config).

    The model is trained with the deployable settings (high-pass, drop_c0, vad); the API config
    keeps the defaults, so the API must take the feature settings from the saved model.
    """
    import io

    import soundfile as sf

    from src.antispoof.replay import extract_cm_features, feature_config
    from src.api.service import decode_audio, load_replay_detector
    from src.eval.run_replay import load_clip

    run_cfg = copy.deepcopy(cfg)
    run_cfg["antispoof"]["replay"].update(highpass_hz=120.0, vad=True, align_crop="none")
    run_cfg["features"]["lfcc"]["drop_c0"] = True
    f, y = dataset(run_cfg, ["phone"], 6, seed=11)
    det = GmmPairDetector(run_cfg).fit(f, y)
    (tmp_path / "models").mkdir()
    det.save(tmp_path / "models" / "unseen_device_gmm.npz")
    metrics = {"splits": {"unseen_device": {"detectors": {"gmm": {
        "model_path": "models/unseen_device_gmm.npz", "threshold": 0.5}}}}}
    (tmp_path / "metrics.json").write_text(json.dumps(metrics))

    rng = np.random.default_rng(12)
    x = np.concatenate([np.zeros(SR // 2, np.float32), 0.5 * voice(rng),
                        np.zeros(SR // 2, np.float32)])
    wav = tmp_path / "clip.wav"
    sf.write(wav, x, SR, subtype="PCM_16")
    offline_feats = extract_cm_features(load_clip(str(wav), run_cfg), feature_config(run_cfg))
    offline = det.score_features(offline_feats)

    api_cfg = copy.deepcopy(cfg)
    assert api_cfg["antispoof"]["replay"]["highpass_hz"] is None
    assert api_cfg["features"]["lfcc"]["drop_c0"] is False
    api_cfg["api"]["replay"].update(enabled=True, model_path=str(tmp_path),
                                    split="unseen_device", detector="gmm", threshold=None)
    served, thr = load_replay_detector(api_cfg)
    assert thr == 0.5
    assert served.fcfg == feature_config(run_cfg)
    api = served.score(decode_audio(wav.read_bytes(), api_cfg))
    assert api == offline
    assert offline_feats.shape[1] == feature_dim(run_cfg) < feature_dim(api_cfg)
    buf = io.BytesIO()
    sf.write(buf, x, SR, format="WAV", subtype="PCM_16")
    assert served.score(decode_audio(buf.getvalue(), api_cfg)) == offline


def test_apply_overrides(cfg: dict[str, Any]) -> None:
    from src.config import apply_overrides

    c = apply_overrides(copy.deepcopy(cfg), ["antispoof.replay.highpass_hz=120",
                                             "antispoof.replay.align_crop=speech"])
    assert c["antispoof"]["replay"]["highpass_hz"] == 120
    assert c["antispoof"]["replay"]["align_crop"] == "speech"
    for bad in ("antispoof.replay.nope=1", "nosection.x=1", "noequals"):
        with pytest.raises(ValueError):
            apply_overrides(copy.deepcopy(cfg), [bad])


def test_highpass_removes_rumble(cfg: dict[str, Any]) -> None:
    from src.data.audio import highpass

    t = np.arange(SR) / SR
    rumble = np.sin(2 * np.pi * 40 * t).astype(np.float32)
    tone = np.sin(2 * np.pi * 1000 * t).astype(np.float32)
    y = highpass(rumble + tone, SR, 120.0, 4)
    mid = slice(SR // 4, 3 * SR // 4)
    assert np.abs(y[mid] - tone[mid]).max() < 0.05
    c = copy.deepcopy(cfg)
    c["antispoof"]["replay"]["highpass_hz"] = 120.0
    x = voice(np.random.default_rng(3))
    assert not np.allclose(make_detector("gmm", c).features(x + 0.5 * rumble),
                           make_detector("gmm", cfg).features(x + 0.5 * rumble))


def test_nonspeech_mode_needs_vad_off(cfg: dict[str, Any]) -> None:
    c = copy.deepcopy(cfg)
    c["antispoof"]["replay"]["align_crop"] = "nonspeech"
    with pytest.raises(ValueError, match="vad = false"):
        make_detector("gmm", c)
    c["antispoof"]["replay"]["vad"] = False
    make_detector("gmm", c)
    c["antispoof"]["replay"]["align_crop"] = "bogus"
    with pytest.raises(ValueError, match="align_crop"):
        make_detector("gmm", c)


def test_aligned_crop_recovers_source_span(cfg: dict[str, Any]) -> None:
    from src.antispoof.align import aligned_crop, bonafide_crop
    from src.data.audio import vad_bounds

    rng = np.random.default_rng(6)
    src = np.concatenate([np.zeros(SR // 2, np.float32), voice(rng),
                          np.zeros(SR // 2, np.float32)])
    lag = int(1.3 * SR)
    rp = np.zeros(lag + src.size + SR, np.float32)
    rp[lag:lag + src.size] = replay(src, "phone", rng) * 0.5
    t = np.arange(SR // 10) / SR
    rp[SR // 5:SR // 5 + t.size] += np.sin(2 * np.pi * 50 * t) * 0.9   # click/rumble before
    rp[-SR // 2:] += 0.9 * rng.standard_normal(SR // 2) * (np.arange(SR // 2) < SR // 20)
    crop, info = aligned_crop(rp, src, cfg)
    b0, b1 = vad_bounds(src, SR, cfg["audio"]["vad"], cfg["audio"]["eps"])
    assert abs(info["lag_s"] - 1.3) < 0.02 and info["clamped_s"] == 0   # filter delay, reverb
    assert crop.size == b1 - b0 == bonafide_crop(src, cfg).size
    assert abs(np.abs(crop).max() - cfg["audio"]["peak_target"]) < 1e-5
    rest, _ = aligned_crop(rp, src, cfg, "nonspeech")
    assert rest.size == rp.size - crop.size
    assert np.abs(rest).max() > 0.5                     # the 50 Hz burst lies outside speech
    assert bonafide_crop(src, cfg, "nonspeech").size == src.size - (b1 - b0)


def test_align_crop_model_refuses_raw_audio(cfg: dict[str, Any]) -> None:
    c = copy.deepcopy(cfg)
    c["antispoof"]["replay"]["align_crop"] = "speech"
    f, y = dataset(cfg, ["phone"], 4, seed=7)
    det = make_detector("svm", c).fit(f, y)
    assert np.isfinite(det.score_features(f[0]))
    with pytest.raises(ValueError, match="offline control"):
        det.score(voice(np.random.default_rng(0)))


def test_shortcut_detector_uses_duration(cfg: dict[str, Any], tmp_path: Path) -> None:
    rng = np.random.default_rng(8)
    det = make_detector("shortcut", cfg)
    pad = np.zeros(SR, np.float32)
    bf = [det.features(voice(rng, 1.0)) for _ in range(6)]
    rp = [det.features(np.concatenate([pad, voice(rng, 1.0), pad])) for _ in range(6)]
    assert bf[0].shape == (1, 6 + len(cfg["antispoof"]["replay"]["shortcut"]["energy_percentiles"]))
    det.fit(bf + rp, [1] * 6 + [0] * 6)
    s = [det.score_features(f) for f in bf + rp]
    assert compute_eer([1] * 6 + [0] * 6, s) == 0.0
    det.save(tmp_path / "s.npz")
    assert load_detector(tmp_path / "s.npz", cfg).score_features(bf[0]) == pytest.approx(s[0])


def test_rotation_assignments() -> None:
    from src.data.own import unseen_device_assignments, unseen_device_fold

    corpus = replay_corpus(own_manifest(1), ["free", "digits"])
    a = unseen_device_assignments(corpus, 0.5, 100, 0)
    assert len(a) == 2 * 3                              # 2 sessions x C(3 devices, 2)
    folds = [unseen_device_fold(corpus, set(d), set(s)) for d, s in a]
    for f in folds:
        _assert_valid_split(corpus, f)
    assert any(f.equals(unseen_device_split(corpus, 0.5, s)) for s in range(3) for f in folds)
    assert len(unseen_device_assignments(corpus, 0.5, 4, 0)) == 4
    assert unseen_device_assignments(corpus, 0.5, 4, 0) == unseen_device_assignments(
        corpus, 0.5, 4, 0)


def test_error_rates_and_selection() -> None:
    from src.eval.run_replay import error_rates, select_detector

    ev = pd.DataFrame({"label": [1, 1, 1, 0, 0, 0, 0], "score": [2, 0.5, -1, -2, 1, -3, -4],
                       "device": ["laptop_mic"] * 3 + ["phone", "phone", "tablet", "tablet"],
                       "distance": ["", "", "", "20", "100", "20", "100"],
                       "session": [1, 1, 2, 1, 1, 2, 2], "src_kind": ["digits"] * 7})
    er = error_rates(ev, 0.0, 0.95)
    assert (er["apcer"]["k"], er["apcer"]["n"]) == (1, 4)
    assert (er["bpcer"]["k"], er["bpcer"]["n"]) == (1, 3)
    assert er["apcer_by"]["device"]["phone"]["k"] == 1
    assert er["apcer_by"]["device"]["tablet"]["k"] == 0
    assert er["bpcer_by"]["session"]["2"]["k"] == 1
    block = {"detectors": {"gmm": {"dev_oof_eer": 0.0}, "svm": {"dev_oof_eer": 0.0}}}
    assert select_detector(block, ["gmm", "svm"], ["gmm", "svm"])["detector"] == "gmm"
    block["detectors"]["svm"]["dev_oof_eer"] = -1.0
    assert select_detector(block, ["gmm", "svm"], ["gmm", "svm"])["detector"] == "svm"
    block["detectors"]["shortcut"] = {"dev_oof_eer": -2.0}
    assert select_detector(block, ["gmm", "svm", "shortcut"], ["gmm", "svm"])["detector"] == "svm"
    assert select_detector(block, ["shortcut"], ["gmm", "svm"]) is None


def test_system_rates_counts_and_ci() -> None:
    from src.eval.run_system import system_rates

    t = pd.DataFrame({"scenario": ["genuine"] * 3 + ["replay"] * 2, "claimed": ["spk01"] * 5,
                      "speaker_ok": [1, 1, 0, 1, 1], "digits_ok": [1, 1, 1, 1, 0],
                      "cm_ok": [1, 1, 1, 0, 1], "accept_cm_off": [1, 1, 0, 1, 0],
                      "accept_cm_on": [1, 1, 0, 0, 0], "device": ["laptop_mic"] * 3 + ["tablet"] * 2,
                      "distance": ["", "", "", "20", "100"]}).astype({c: bool for c in (
                          "speaker_ok", "digits_ok", "cm_ok", "accept_cm_off", "accept_cm_on")})
    r = system_rates(t, 0.95)
    assert r["impostor"] == {"n": 0}
    g = r["genuine"]["accept_cm_on"]
    assert (g["k"], g["n"]) == (2, 3) and 0 < g["ci"][0] < 2 / 3 < g["ci"][1] < 1
    assert r["replay"]["accept_cm_off"]["k"] == 1 and r["replay"]["accept_cm_on"]["k"] == 0
    assert r["replay"]["by"]["distance"]["20"]["accept_cm_off"]["k"] == 1
