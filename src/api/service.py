"""Model loading and wiring: in-memory audio decoding, enroll / challenge / verify / delete."""

from __future__ import annotations

import io
import json
import logging
import secrets
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import soundfile as sf

from src.antispoof.replay import NoFramesError
from src.api.db import Database, open_database
from src.api.template_crypto import TemplateDecryptError
from src.challenge.asr import WhisperASR
from src.challenge.digits import challenge_from_config
from src.challenge.pipeline import decide, rejection_reason
from src.data.audio import process_audio
from src.eval.live_stats import aggregate, attempts_csv
from src.models.ecapa import EcapaEmbedder
from src.repro import git_commit_hash, git_dirty_files
from src.verification.enroll_quality import (
    NO_SPEECH,
    SPEECH_TOO_SHORT,
    UNDECODABLE,
    assess,
)
from src.verification.verifier import EcapaVerifier

SUPPORTED_SPEAKER_MODELS = ("ecapa",)
log = logging.getLogger(__name__)
OPERATOR_SOURCE = "operator"   # attempts.source of /verify; NULL = logged before the column existed


def code_version() -> str:
    """Git commit stored with every attempt; '+dirty' if tracked files outside results/ differ."""
    return git_commit_hash() + ("+dirty" if git_dirty_files() else "")


class ApiError(Exception):
    """Error with an HTTP status code and optional extra JSON fields, mapped by the app."""

    def __init__(self, status_code: int, detail: str, **extra: Any) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.extra = extra


class NoSpeechError(ApiError):
    """Nothing to evaluate (digital silence or no speech frame): a bad upload, not an attempt."""

    def __init__(self) -> None:
        super().__init__(400, "no speech in the recording")


@contextmanager
def template_errors() -> Iterator[None]:
    """A template that does not decrypt is a server fault: logged, 500, never a decision."""
    try:
        yield
    except TemplateDecryptError as e:
        log.error("voice template unreadable: %s", e)
        raise ApiError(500, "voice template unreadable") from None


# Audio decoding (memory only)

def _ffmpeg_decode(data: bytes, sr: int, ffmpeg_bin: str, timeout: float) -> np.ndarray:
    """Decode any ffmpeg-readable container via stdin/stdout pipes to float32 mono at `sr`."""
    cmd = [ffmpeg_bin, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
           "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", str(sr), "pipe:1"]
    try:
        proc = subprocess.run(cmd, input=data, capture_output=True, timeout=timeout, check=False)
    except FileNotFoundError:
        raise ApiError(500, f"ffmpeg not found: {ffmpeg_bin}") from None
    except subprocess.TimeoutExpired:
        raise ApiError(400, "audio decoding timed out") from None
    if proc.returncode != 0 or not proc.stdout:
        msg = proc.stderr.decode("utf-8", "replace").strip().splitlines()
        raise ApiError(400, f"cannot decode audio: {msg[-1] if msg else 'empty output'}")
    return np.frombuffer(proc.stdout, dtype="<f4").astype(np.float32)


def decode_raw(data: bytes, cfg: dict[str, Any]) -> tuple[np.ndarray, int]:
    """Upload bytes -> decoded float32 samples (n,) or (n, channels) and their rate."""
    if not data:
        raise ApiError(400, "empty audio upload")
    sr_out = int(cfg["audio"]["sample_rate"])
    try:  # WAV / FLAC / OGG directly from memory
        wav, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except (sf.LibsndfileError, RuntimeError, TypeError):  # browser formats: webm/opus, mp4/aac
        a = cfg["api"]
        wav, sr = _ffmpeg_decode(data, sr_out, a["ffmpeg_bin"], float(a["ffmpeg_timeout_seconds"])), sr_out
    return wav, sr


def prepare_audio(wav: np.ndarray, sr: int, cfg: dict[str, Any]) -> np.ndarray:
    """Decoded samples -> float32 mono at audio.sample_rate, preprocessed like the stage 4 runs."""
    sr_out = int(cfg["audio"]["sample_rate"])
    audio = process_audio(wav, sr, cfg, vad=bool(cfg["ecapa"]["vad"]))
    min_s = float(cfg["api"]["min_audio_seconds"])
    if audio.size < min_s * sr_out:
        raise ApiError(400, f"audio too short: {audio.size / sr_out:.2f} s < {min_s} s")
    if float(np.max(np.abs(audio))) < float(cfg["audio"]["eps"]):   # e.g. a muted microphone
        raise NoSpeechError
    return audio


def decode_audio(data: bytes, cfg: dict[str, Any]) -> np.ndarray:
    """Upload bytes -> model input (decode_raw + prepare_audio)."""
    return prepare_audio(*decode_raw(data, cfg), cfg)


# Threshold

def load_threshold(cfg: dict[str, Any]) -> tuple[float, str]:
    """Read the speaker threshold from api.threshold_file at the dotted api.threshold_key."""
    a = cfg["api"]
    path = Path(a["threshold_file"])
    with open(path, encoding="utf-8") as f:
        node: Any = json.load(f)
    for part in str(a["threshold_key"]).split("."):
        node = node[part]
    return float(node), f"{path}:{a['threshold_key']}"


# Stage 5 hook

class ReplayDetector(Protocol):
    """Replay countermeasure: audio -> score, higher = more likely bona fide."""

    def score(self, audio: np.ndarray) -> float: ...


def load_replay_detector(cfg: dict[str, Any]) -> tuple[ReplayDetector | None, float | None]:
    """Return (detector, threshold), or (None, None) when api.replay.enabled is false.

    Model and dev threshold come from the metrics.json of the run_replay run at
    api.replay.model_path (api.replay.split / api.replay.detector); a non-null
    api.replay.threshold overrides the threshold.
    """
    r = cfg["api"]["replay"]
    if not r["enabled"]:
        return None, None
    if not r.get("model_path"):
        raise ValueError("api.replay.enabled needs api.replay.model_path "
                         "(a results/replay/<run_id> directory or its metrics.json)")
    from src.antispoof.replay import load_from_run

    detector, threshold, _ = load_from_run(r["model_path"], r["split"], r["detector"], cfg)
    if r.get("threshold") is not None:
        threshold = float(r["threshold"])
    return detector, threshold


# Service

def warm_up_signal(sr: int) -> np.ndarray:
    """One second of a 440 Hz tone at half scale."""
    return (0.5 * np.sin(2.0 * np.pi * 440.0 * np.arange(sr) / sr)).astype(np.float32)


class VoiceAccessService:
    """Enroll / challenge / verify / delete on top of the database and injected models."""

    def __init__(
        self,
        cfg: dict[str, Any],
        db: Database,
        embedder: Any,
        asr: WhisperASR,
        threshold: float,
        threshold_source: str = "",
        replay: ReplayDetector | None = None,
        replay_threshold: float | None = None,
        clock: Callable[[], float] = time.time,
        git_commit: str | None = None,
    ) -> None:
        model = cfg["api"]["speaker_model"]
        if model not in SUPPORTED_SPEAKER_MODELS:
            raise ValueError(f"api.speaker_model must be one of {SUPPORTED_SPEAKER_MODELS}")
        self.cfg = cfg
        self.db = db
        self.embedder = embedder
        self.verifier = EcapaVerifier(embedder)
        self.model_name = str(getattr(embedder, "name", cfg["ecapa"]["model_source"]))
        self.asr = asr
        self.threshold = float(threshold)
        self.threshold_source = threshold_source
        self.replay = replay
        self.replay_threshold = replay_threshold
        self.clock = clock
        self.git_commit = code_version() if git_commit is None else git_commit
        self._infer_lock = threading.Lock()  # one inference at a time on the shared models

    def _require_user(self, user_id: int) -> Any:
        user = self.db.get_user(user_id)
        if user is None:
            raise ApiError(404, f"unknown user {user_id}")
        return user

    def _templates(self, user_id: int) -> list[np.ndarray]:
        """Decrypted templates of the served model."""
        with template_errors():
            return self.db.get_embeddings(user_id, self.model_name)

    def _enroll_audio(self, data: bytes, name: str, route: str) -> tuple[np.ndarray, dict[str, Any]]:
        """Decode a recording offered as an enrollment and check its quality (422 if rejected).

        The one gate for every way of adding a template. Each recording is logged with its outcome
        and measurements (table enroll_attempts), never with audio or an embedding.
        """
        try:
            raw, sr = decode_raw(data, self.cfg)
            audio = prepare_audio(raw, sr, self.cfg)
        except ApiError as e:
            if e.status_code == 400:
                reason = NO_SPEECH if isinstance(e, NoSpeechError) else UNDECODABLE
                self.db.log_enrollment(name, route, self.clock(), [reason], [], {})
            raise
        with self._infer_lock:
            q = assess(raw, audio, self.embedder.embed, self.cfg)
        self.db.log_enrollment(name, route, self.clock(), q.errors, q.warnings, q.metrics)
        speech = q.metrics["speech_seconds"]
        if q.errors:
            min_s = float(self.cfg["api"]["min_enroll_speech_seconds"])
            detail = f"enrollment speech too short: {speech:.1f} s < {min_s:.1f} s" \
                if q.errors == (SPEECH_TOO_SHORT,) else "enrollment recording rejected"
            raise ApiError(422, detail, reasons=list(q.errors))
        return audio, {"audio_seconds": audio.size / int(self.cfg["audio"]["sample_rate"]),
                       "speech_seconds": speech, "quality_warnings": list(q.warnings)}

    def _enroll_embedding(self, data: bytes, name: str, route: str
                          ) -> tuple[np.ndarray, dict[str, Any]]:
        """Quality check, then the embedding of the whole recording."""
        audio, info = self._enroll_audio(data, name, route)
        with self._infer_lock:
            emb = self.embedder.embed(audio)
        return emb, info

    def _cm_score(self, audio: np.ndarray) -> float | None:
        """Replay CM score, None when api.replay.enabled is false. Call with _infer_lock held."""
        if self.replay is None:
            return None
        try:
            return float(self.replay.score(audio))
        except NoFramesError:
            raise NoSpeechError from None

    def warm_up(self) -> None:
        """One dummy pass of the decoder and every model, so the first attempt has no start-up cost.

        Uses one second of a tone (the CM refuses silence) and stores nothing. The models keep no state between calls and
        Whisper runs at temperature 0 (no random sampling), so later results do not change.
        """
        sr = int(self.cfg["audio"]["sample_rate"])
        buf = io.BytesIO()
        sf.write(buf, warm_up_signal(sr), sr, format="WAV")
        a = self.cfg["api"]
        audio = _ffmpeg_decode(buf.getvalue(), sr, a["ffmpeg_bin"],
                               float(a["ffmpeg_timeout_seconds"]))
        with self._infer_lock:
            self._cm_score(audio)
            self.asr.warmup()
            self.embedder.embed(audio)

    def _enroll_result(self, user_id: int, name: str, info: dict[str, Any]) -> dict[str, Any]:
        return {"user_id": user_id, "name": name, "model_name": self.model_name,
                "n_embeddings": self.db.count_embeddings(user_id, self.model_name), **info}

    def enroll(self, name: str, data: bytes) -> dict[str, Any]:
        """Embed free speech; create the user or add an embedding to an existing one."""
        name = name.strip()
        if not name or len(name) > int(self.cfg["api"]["max_name_length"]):
            raise ApiError(422, "name must be 1..max_name_length characters")
        emb, info = self._enroll_embedding(data, name, "enroll")
        now = self.clock()
        user = self.db.get_user_by_name(name)
        user_id = int(user["id"]) if user is not None else self.db.create_user(name, now)
        self.db.add_embedding(user_id, self.model_name, emb, now)
        return self._enroll_result(user_id, name, info)

    def add_sample(self, user_id: int, data: bytes) -> dict[str, Any]:
        """Add one enrollment embedding to an existing user (template = mean, as before)."""
        user = self._require_user(user_id)
        emb, info = self._enroll_embedding(data, user["name"], "add_sample")
        return self.store_sample(user_id, emb, info)

    def store_sample(self, user_id: int, emb: np.ndarray,
                     info: dict[str, Any]) -> dict[str, Any]:
        """Append one served-model embedding (admin add-sample and approved user requests)."""
        user = self._require_user(user_id)
        self.db.add_embedding(user_id, self.model_name, emb, self.clock())
        return self._enroll_result(user_id, user["name"], info)

    def check_sample(self, user_id: int, data: bytes) -> dict[str, Any]:
        """Checks of an enrollment-request sample: the checks of verify() except the digits.

        Quality check as for enrollment (422), then the replay CM (if enabled) and the ECAPA
        cosine against the current template (mean of served-model embeddings), decided by the same
        decide() as verify(); a free-speech sample has no digit challenge, so digits are not
        checked. Nothing is stored here; 409 if the user has no enrollment.
        """
        embs = self._templates(user_id)
        if not embs:
            raise ApiError(409, f"user has no enrollment for {self.model_name}")
        audio, info = self._enroll_audio(data, self._require_user(user_id)["name"], "user_sample")
        with self._infer_lock:
            cm_score = self._cm_score(audio)
            emb = self.embedder.embed(audio)
        score = self.verifier.score_embedding(self.verifier.enroll_embeddings(embs), emb)
        dec = decide("", "", score, self.threshold, cm_score, self.replay_threshold)
        return {"embedding": emb, **info, "accepted": dec.accepted, "score": dec.score,
                "threshold": self.threshold, "score_ok": dec.score_ok, "cm_score": dec.cm_score,
                "cm_threshold": self.replay_threshold, "cm_ok": dec.cm_ok,
                "reject_reason": rejection_reason(True, dec.score_ok, dec.cm_ok)}

    def reenroll(self, user_id: int, data: bytes) -> dict[str, Any]:
        """Replace the user's embeddings of the served model with one new embedding."""
        user = self._require_user(user_id)
        emb, info = self._enroll_embedding(data, user["name"], "reenroll")
        removed = self.db.replace_embeddings(user_id, self.model_name, emb, self.clock())
        return {**self._enroll_result(user_id, user["name"], info), "removed": removed}

    def challenge(self, user_id: int, purpose: str | None = None) -> dict[str, Any]:
        """Random digits (secrets) and a one-time nonce with expiry; `purpose` tags login flows."""
        self._require_user(user_id)
        a = self.cfg["api"]
        ttl = float(a["challenge_ttl_seconds"])
        nonce = secrets.token_urlsafe(int(a["nonce_bytes"]))
        digits = challenge_from_config(self.cfg)
        now = self.clock()
        self.db.create_challenge(user_id, nonce, digits, now, now + ttl, purpose)
        return {"user_id": user_id, "nonce": nonce, "digits": digits, "expires_at": now + ttl,
                "ttl_seconds": ttl}

    def _reject_challenge(self, user_id: int, challenge_id: int | None, expected: str | None,
                          status: int, reason: str, scenario: str,
                          reject_reason: str | None = None,
                          source: str = OPERATOR_SOURCE) -> None:
        self.db.log_attempt(user_id=user_id, challenge_id=challenge_id, created_at=self.clock(),
                            expected=expected, accepted=0, reason=reason, scenario=scenario,
                            reject_reason=reject_reason, **self._provenance(source))
        raise ApiError(status, reason)

    def _provenance(self, source: str) -> dict[str, Any]:
        """Logged with every attempt; never enters the decision."""
        return {"cm_threshold": self.replay_threshold, "git_commit": self.git_commit,
                "source": source}

    def _scenario(self, scenario: str | None) -> str:
        a = self.cfg["api"]
        s = a["default_scenario"] if scenario is None else scenario
        if s not in a["scenarios"]:
            raise ApiError(422, f"scenario must be one of {list(a['scenarios'])}")
        return str(s)

    def verify(self, user_id: int, nonce: str, data: bytes,
               scenario: str | None = None, source: str = OPERATOR_SOURCE,
               receive_s: float | None = None) -> dict[str, Any]:
        """CM (if enabled) AND Whisper digits == challenge AND ECAPA cosine >= threshold.

        `scenario` is an operator label stored for live statistics and `source` the calling flow
        (operator /verify or login); neither enters the decision. `receive_s` is the time it took
        to read the upload, logged with the times of the stages. A recording without speech is
        refused (400) before any decision: no attempt is logged, but the challenge is used up.
        """
        scenario = self._scenario(scenario)
        self._require_user(user_id)
        ch = self.db.get_challenge(nonce)
        if ch is None:
            raise ApiError(404, "unknown challenge nonce")
        if ch.user_id != user_id:
            self._reject_challenge(user_id, None, None, 403, "challenge issued for another user",
                                   scenario, source=source)
        if not self.db.consume_challenge(nonce, self.clock()):
            self._reject_challenge(user_id, ch.id, ch.digits, 409, "challenge already used",
                                   scenario, source=source)
        if self.clock() > ch.expires_at:
            self._reject_challenge(user_id, ch.id, ch.digits, 410, "challenge expired", scenario,
                                   "expired", source)
        embs = self._templates(user_id)
        if not embs:
            self._reject_challenge(user_id, ch.id, ch.digits, 409,
                                   f"user has no enrollment for {self.model_name}", scenario,
                                   source=source)

        t0 = time.perf_counter()
        audio = decode_audio(data, self.cfg)
        t_decoded = time.perf_counter()

        with self._infer_lock:
            t_locked = time.perf_counter()
            cm_score = self._cm_score(audio)
            t_cm = time.perf_counter() - t_locked
            text, recognized, t_asr = self.asr.recognize_digits(audio)
            t1 = time.perf_counter()
            score = self.verifier.score(self.verifier.enroll_embeddings(embs), audio)
            t_sv = time.perf_counter() - t1
        dec = decide(ch.digits, recognized, score, self.threshold, cm_score, self.replay_threshold)
        accepted, cm_ok = dec.accepted, dec.cm_ok
        reasons = [r for r, bad in (("replay", not cm_ok), ("digits", not dec.digits_ok),
                                    ("speaker", not dec.score_ok)) if bad]
        reject_reason = rejection_reason(dec.digits_ok, dec.score_ok, cm_ok)
        attempt_id = self.db.log_attempt(
            user_id=user_id, challenge_id=ch.id, created_at=self.clock(), expected=ch.digits,
            asr_text=text, recognized=recognized, digits_ok=int(dec.digits_ok), score=dec.score,
            threshold=self.threshold, score_ok=int(dec.score_ok), cm_score=cm_score,
            cm_ok=int(cm_ok), accepted=int(accepted), reason=",".join(reasons) or None,
            latency_s=time.perf_counter() - t0, scenario=scenario, reject_reason=reject_reason,
            receive_s=receive_s, decode_s=t_decoded - t0, wait_s=t_locked - t_decoded, cm_s=t_cm,
            asr_s=t_asr, speaker_s=t_sv, duration_s=audio.size / int(self.cfg["audio"]["sample_rate"]),
            **self._provenance(source))
        return {
            "user_id": user_id, "accepted": accepted,
            "decision": "accepted" if accepted else "rejected",
            "scenario": scenario, "reject_reason": reject_reason,
            "asr": {"text": text, "recognized": recognized, "expected": ch.digits,
                    "digits_ok": dec.digits_ok, "latency_s": t_asr},
            "speaker": {"model_name": self.model_name, "score": dec.score,
                        "threshold": self.threshold, "score_ok": dec.score_ok, "latency_s": t_sv},
            "replay": {"enabled": self.replay is not None, "score": cm_score,
                       "threshold": self.replay_threshold, "cm_ok": cm_ok},
            "attempt_id": attempt_id,
        }

    def report_timing(self, nonce: str, timing: dict[str, float]) -> None:
        """Browser times of a finished attempt; statistics only, the caller learns nothing."""
        max_s = float(self.cfg["api"]["client_timing_max_seconds"])
        t = timing
        if t["click_to_decision_s"] > max_s \
                or t["recording_s"] + t["stop_to_decision_s"] > t["click_to_decision_s"] \
                or t["request_s"] > t["stop_to_decision_s"]:
            raise ApiError(422, "implausible times")
        self.db.add_client_timing(nonce, t, self.clock(), max_s)

    def delete_user(self, user_id: int) -> dict[str, Any]:
        """GDPR withdrawal: remove the user with all embeddings, challenges and attempts."""
        self._require_user(user_id)
        return {"user_id": user_id, "deleted": self.db.delete_user(user_id)}

    def stats(self, user_id: int | None = None) -> dict[str, Any]:
        """Live per-scenario statistics over the attempt log, optionally for one user."""
        if user_id is not None:
            self._require_user(user_id)
        return {"user_id": user_id,
                **aggregate(self.db.list_attempts(user_id), self.cfg["api"]["scenarios"])}

    def stats_csv(self, user_id: int | None = None) -> str:
        if user_id is not None:
            self._require_user(user_id)
        return attempts_csv(self.db.list_attempts(user_id), self.db.list_client_timings())

    def health(self) -> dict[str, Any]:
        return {"status": "ok", "speaker_model": self.model_name, "threshold": self.threshold,
                "threshold_source": self.threshold_source, "asr_model": self.cfg["asr"]["model"],
                "replay_enabled": self.replay is not None,
                "audio_bits_per_second": int(self.cfg["api"]["audio_bits_per_second"]),
                "quality_hints": {k: float(v) for k, v in self.cfg["api"]["quality_hints"].items()},
                "min_enroll_speech_seconds": float(self.cfg["api"]["min_enroll_speech_seconds"]),
                "scenarios": [str(s) for s in self.cfg["api"]["scenarios"]],
                "csrf_header": str(self.cfg["auth"]["csrf_header"])}


def build_service(cfg: dict[str, Any]) -> VoiceAccessService:
    """Open the database and load ECAPA and Whisper once (eagerly, on cfg['device'])."""
    db = open_database(cfg)   # first: a missing key must not cost a model load
    threshold, source = load_threshold(cfg)
    embedder = EcapaEmbedder(cfg)
    _ = embedder.encoder
    asr = WhisperASR(cfg)
    _ = asr.transcriber
    replay, replay_thr = load_replay_detector(cfg)
    svc = VoiceAccessService(cfg, db, embedder, asr, threshold, source, replay, replay_thr)
    if cfg["api"]["warmup_at_start"]:
        svc.warm_up()
    return svc
