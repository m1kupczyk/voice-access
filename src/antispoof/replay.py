"""Replay countermeasures on LFCC: GMM pair (bona fide vs replay) and SVM on utterance statistics.

Conventions: label 1 = bona fide, 0 = replay; higher score = more likely bona fide; a clip is
accepted as bona fide if score >= threshold (same as api.replay.threshold).

Both detectors share fit / score_features / score / save / load. Models are saved as .npz
(no pickle) together with the feature configuration used in training, so a loaded model
always extracts the same features.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVC

from src.data.audio import vad_trim
from src.features.lfcc import extract_lfcc
from src.models.gmm_ubm import frame_loglik_sum

BONAFIDE, REPLAY = 1, 0


def feature_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Subset of the config that determines CM features (stored with every saved model)."""
    a = cfg["audio"]
    return {"audio": {"sample_rate": int(a["sample_rate"]), "eps": float(a["eps"]),
                      "vad": dict(a["vad"])},
            "features": {"lfcc": dict(cfg["features"]["lfcc"])},
            "vad": bool(cfg["antispoof"]["replay"]["vad"])}


def extract_cm_features(audio: np.ndarray, fcfg: dict[str, Any]) -> np.ndarray:
    """Optional VAD trim, then LFCC. `fcfg` comes from `feature_config`."""
    a = fcfg["audio"]
    if fcfg["vad"]:
        audio = vad_trim(audio, a["sample_rate"], a["vad"], a["eps"])
    return extract_lfcc(audio, fcfg)


def _check_training(feats: Sequence[np.ndarray], labels: Sequence[int]) -> np.ndarray:
    y = np.asarray(labels).astype(int).ravel()
    if len(feats) != y.size:
        raise ValueError("feats and labels must have the same length")
    if set(np.unique(y)) != {BONAFIDE, REPLAY}:
        raise ValueError("training needs both bona fide (1) and replay (0) clips")
    return y


class ReplayDetector(ABC):
    """Common interface: fit on per-clip LFCC matrices, score audio or features."""

    name: ClassVar[str]

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.fcfg = feature_config(cfg)

    def features(self, audio: np.ndarray) -> np.ndarray:
        return extract_cm_features(audio, self.fcfg)

    @abstractmethod
    def fit(self, feats: Sequence[np.ndarray], labels: Sequence[int]) -> ReplayDetector:
        """Train on per-clip feature matrices (T_i, D) with labels 1 = bona fide, 0 = replay."""

    @abstractmethod
    def score_features(self, feats: np.ndarray) -> float:
        """Score one clip's feature matrix; higher = more likely bona fide."""

    @abstractmethod
    def _state(self) -> dict[str, np.ndarray]: ...

    @abstractmethod
    def _set_state(self, z: Any) -> None: ...

    def score(self, audio: np.ndarray) -> float:
        """Audio (preprocessed like decode_audio / load_audio) -> CM score."""
        feats = self.features(audio)
        if feats.shape[0] == 0:
            raise ValueError("replay CM: no frames left after VAD")
        return self.score_features(feats)

    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, kind=np.array(self.name),
                            feature_config=np.array(json.dumps(self.fcfg)), **self._state())

    @classmethod
    def load(cls, path: str | Path, cfg: dict[str, Any]) -> ReplayDetector:
        """Load any saved detector; features follow the training-time configuration."""
        with np.load(path, allow_pickle=False) as z:
            kind = str(z["kind"])
            if kind not in DETECTORS:
                raise ValueError(f"{path}: unknown detector kind '{kind}'")
            det = DETECTORS[kind](cfg)
            det.fcfg = json.loads(str(z["feature_config"]))
            if det.fcfg["audio"]["sample_rate"] != int(cfg["audio"]["sample_rate"]):
                raise ValueError(f"{path}: trained at another audio.sample_rate")
            det._set_state(z)
        return det


class GmmPairDetector(ReplayDetector):
    """Two diagonal GMMs on LFCC frames; score = mean frame log p(x|bona fide) - log p(x|replay)."""

    name = "gmm"

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__(cfg)
        self.params: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def _frames(self, feats: Sequence[np.ndarray], rng: np.random.Generator) -> np.ndarray:
        cap = self.cfg["antispoof"]["replay"]["gmm"]["max_frames_per_utt"]
        out = []
        for f in feats:
            if cap is not None and f.shape[0] > int(cap):
                f = f[np.sort(rng.choice(f.shape[0], int(cap), replace=False))]
            out.append(f)
        return np.concatenate(out, axis=0)

    def fit(self, feats: Sequence[np.ndarray], labels: Sequence[int]) -> GmmPairDetector:
        y = _check_training(feats, labels)
        g = self.cfg["antispoof"]["replay"]["gmm"]
        seed = int(self.cfg["seed"])
        rng = np.random.default_rng(seed)
        for cls in (BONAFIDE, REPLAY):
            x = self._frames([f for f, lab in zip(feats, y) if lab == cls], rng)
            if x.shape[0] < int(g["n_components"]):
                raise ValueError(f"gmm CM: {x.shape[0]} frames < n_components for class {cls}")
            gm = GaussianMixture(
                n_components=int(g["n_components"]), covariance_type="diag",
                max_iter=int(g["max_iter"]), tol=float(g["em_tol"]),
                reg_covar=float(g["reg_covar"]), init_params=g["init_params"],
                random_state=seed).fit(x)
            self.params[cls] = (gm.weights_.astype(np.float64), gm.means_.astype(np.float64),
                                gm.covariances_.astype(np.float64))
        return self

    def score_features(self, feats: np.ndarray) -> float:
        chunk = int(self.cfg["antispoof"]["replay"]["gmm"]["score_chunk_frames"])
        ll = {c: frame_loglik_sum(feats, *self.params[c], chunk) for c in (BONAFIDE, REPLAY)}
        return (ll[BONAFIDE] - ll[REPLAY]) / max(feats.shape[0], 1)

    def _state(self) -> dict[str, np.ndarray]:
        return {f"{k}_{c}": v for c, p in self.params.items()
                for k, v in zip(("weights", "means", "variances"), p)}

    def _set_state(self, z: Any) -> None:
        self.params = {c: (z[f"weights_{c}"], z[f"means_{c}"], z[f"variances_{c}"])
                       for c in (BONAFIDE, REPLAY)}


def utterance_stats(feats: np.ndarray) -> np.ndarray:
    """Per-clip statistics: concatenated frame mean and standard deviation, shape (2 * D,)."""
    if feats.shape[0] == 0:
        raise ValueError("utterance_stats: empty feature matrix")
    return np.concatenate([feats.mean(0), feats.std(0)]).astype(np.float64)


class SvmDetector(ReplayDetector):
    """SVM on standardized utterance statistics; score = SVM decision value (bona fide > 0)."""

    name = "svm"
    KERNELS = ("rbf", "linear")

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__(cfg)
        self.state: dict[str, np.ndarray] = {}

    def fit(self, feats: Sequence[np.ndarray], labels: Sequence[int]) -> SvmDetector:
        y = _check_training(feats, labels)
        s = self.cfg["antispoof"]["replay"]["svm"]
        if s["kernel"] not in self.KERNELS:
            raise ValueError(f"svm CM: kernel must be one of {self.KERNELS}")
        x = np.stack([utterance_stats(f) for f in feats])
        mu = x.mean(0)
        sd = np.maximum(x.std(0), float(s["std_floor"]))
        xs = (x - mu) / sd
        gamma = (1.0 / (xs.shape[1] * max(float(xs.var()), float(s["std_floor"])))
                 if s["gamma"] == "scale" else float(s["gamma"]))
        m = SVC(kernel=s["kernel"], C=float(s["C"]), gamma=gamma,
                class_weight=s["class_weight"]).fit(xs, y)
        if list(m.classes_) != [REPLAY, BONAFIDE]:
            raise RuntimeError("svm CM: unexpected class order")
        # Binary SVC: decision = dual_coef_ @ K(sv, x) + intercept_, positive = classes_[1].
        self.state = {"mu": mu, "sd": sd, "sv": m.support_vectors_.astype(np.float64),
                      "dual_coef": m.dual_coef_[0].astype(np.float64),
                      "intercept": np.array(float(m.intercept_[0])),
                      "gamma": np.array(gamma), "kernel": np.array(s["kernel"])}
        return self

    def score_features(self, feats: np.ndarray) -> float:
        st = self.state
        x = (utterance_stats(feats) - st["mu"]) / st["sd"]
        if str(st["kernel"]) == "rbf":
            k = np.exp(-float(st["gamma"]) * ((st["sv"] - x) ** 2).sum(1))
        else:
            k = st["sv"] @ x
        return float(st["dual_coef"] @ k + float(st["intercept"]))

    def _state(self) -> dict[str, np.ndarray]:
        return dict(self.state)

    def _set_state(self, z: Any) -> None:
        self.state = {k: z[k] for k in ("mu", "sd", "sv", "dual_coef", "intercept", "gamma",
                                        "kernel")}


DETECTORS: dict[str, type[ReplayDetector]] = {"gmm": GmmPairDetector, "svm": SvmDetector}


def make_detector(name: str, cfg: dict[str, Any]) -> ReplayDetector:
    if name not in DETECTORS:
        raise ValueError(f"unknown replay detector '{name}', expected one of {list(DETECTORS)}")
    return DETECTORS[name](cfg)


def load_detector(path: str | Path, cfg: dict[str, Any]) -> ReplayDetector:
    return ReplayDetector.load(path, cfg)


def out_of_fold_scores(
    make: Callable[[], ReplayDetector], feats: Sequence[np.ndarray], labels: Sequence[int],
    groups: Sequence[Any], n_folds: int, seed: int,
) -> np.ndarray:
    """Grouped, stratified K-fold scores: each clip is scored by a model not trained on its group.

    Groups are source clips (a bona fide clip together with all its replays), so no content is
    shared between the training and scored parts. Used to pick the threshold on dev.
    """
    y = np.asarray(labels).astype(int)
    g = np.asarray(groups)
    k = min(int(n_folds), len(np.unique(g)))
    if k < 2:
        raise ValueError("out-of-fold scoring needs at least 2 source-clip groups")
    out = np.full(y.size, np.nan)
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    for tr, te in cv.split(np.zeros(y.size), y, g):
        if te.size == 0:
            continue
        det = make().fit([feats[i] for i in tr], y[tr])
        out[te] = [det.score_features(feats[i]) for i in te]
    if np.isnan(out).any():
        raise ValueError("out-of-fold scoring left clips unscored")
    return out


def load_from_run(
    run: str | Path, split: str, detector: str, cfg: dict[str, Any]
) -> tuple[ReplayDetector, float, dict[str, Any]]:
    """Load the model and dev threshold of a run_replay run (directory or its metrics.json).

    Returns (detector, threshold, metrics block of that split/detector).
    """
    p = Path(run)
    metrics_path = p / "metrics.json" if p.is_dir() else p
    if not metrics_path.is_file():
        raise FileNotFoundError(f"replay run metrics not found: {metrics_path}")
    with open(metrics_path, encoding="utf-8") as f:
        m = json.load(f)
    try:
        block = m["splits"][split]["detectors"][detector]
    except KeyError:
        raise KeyError(f"{metrics_path}: no detector '{detector}' for split '{split}'") from None
    det = load_detector(metrics_path.parent / block["model_path"], cfg)
    return det, float(block["threshold"]), block
