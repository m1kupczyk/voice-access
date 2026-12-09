"""Combined decision: transcribed digits match the challenge AND speaker score >= threshold."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.challenge.asr import WhisperASR
from src.verification.scoring import cosine_score


@dataclass(frozen=True)
class ChallengeDecision:
    """Outcome of one challenge-response verification attempt."""

    recognized: str
    digits_ok: bool
    score: float
    score_ok: bool
    accepted: bool
    cm_score: float | None = None
    cm_ok: bool = True


def cm_accepts(cm_score: float | None, cm_threshold: float | None) -> bool:
    """Replay CM check: no CM score = not applied; else bona fide if cm_score >= cm_threshold."""
    if cm_score is None:
        return True
    if cm_threshold is None:
        raise ValueError("replay CM score given without a CM threshold")
    return float(cm_score) >= float(cm_threshold)


def decide(
    challenge: str, recognized: str, score: float, threshold: float,
    cm_score: float | None = None, cm_threshold: float | None = None,
) -> ChallengeDecision:
    """Accept only if digits match exactly, score >= threshold and (if given) the replay CM passes."""
    digits_ok = recognized == challenge
    score_ok = score >= threshold
    cm_ok = cm_accepts(cm_score, cm_threshold)
    return ChallengeDecision(recognized, digits_ok, float(score), score_ok,
                             digits_ok and score_ok and cm_ok,
                             None if cm_score is None else float(cm_score), cm_ok)


REJECT_REASONS = ("speaker", "digits", "both", "expired", "replay_cm")


def rejection_reason(digits_ok: bool, score_ok: bool, cm_ok: bool = True) -> str | None:
    """Category of a scored attempt: None if accepted; a failed replay CM overrides the rest."""
    if not cm_ok:
        return "replay_cm"
    if not digits_ok and not score_ok:
        return "both"
    if not digits_ok:
        return "digits"
    if not score_ok:
        return "speaker"
    return None


class ChallengePipeline:
    """Replay CM (optional) + ASR + speaker embedding + combined decision."""

    def __init__(self, embedder: Any, asr: WhisperASR, threshold: float,
                 replay: Any | None = None, replay_threshold: float | None = None) -> None:
        self.embedder = embedder
        self.asr = asr
        self.threshold = float(threshold)
        self.replay = replay
        self.replay_threshold = replay_threshold

    def verify(self, audio: np.ndarray, challenge: str, template: np.ndarray) -> ChallengeDecision:
        cm_score = None if self.replay is None else float(self.replay.score(audio))
        _, recognized, _ = self.asr.recognize_digits(audio)
        score = cosine_score(template, self.embedder.embed(audio))
        return decide(challenge, recognized, score, self.threshold, cm_score,
                      self.replay_threshold)
