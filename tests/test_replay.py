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
