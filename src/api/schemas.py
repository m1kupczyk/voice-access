"""Pydantic response models for the API."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, SecretStr


class EnrollResponse(BaseModel):
    user_id: int
    name: str
    model_name: str
    n_embeddings: int
    audio_seconds: float
    speech_seconds: float   # VAD speech in the upload (checked against api.min_enroll_speech_seconds)
    quality_warnings: list[str]   # src.verification.enroll_quality reasons that did not reject it


class ChallengeResponse(BaseModel):
    user_id: int
    nonce: str
    digits: str
    expires_at: float
    ttl_seconds: float


class AsrResult(BaseModel):
    text: str
    recognized: str
    expected: str
    digits_ok: bool
    latency_s: float


class SpeakerResult(BaseModel):
    model_name: str
    score: float
    threshold: float
    score_ok: bool
    latency_s: float


class ReplayResult(BaseModel):
    enabled: bool
    score: float | None = None
    threshold: float | None = None
    cm_ok: bool = True


class VerifyResponse(BaseModel):
    user_id: int
    accepted: bool
    decision: str
    scenario: str
    reject_reason: str | None = None
    asr: AsrResult
    speaker: SpeakerResult
    replay: ReplayResult
    attempt_id: int


class TimingRequest(BaseModel):
    """Times measured by the browser (statistics only), all from one monotonic clock."""

    model_config = ConfigDict(extra="forbid")

    nonce: str = Field(max_length=128)
    recording_s: float = Field(ge=0, allow_inf_nan=False)
    request_s: float = Field(ge=0, allow_inf_nan=False)            # verify request sent -> answered
    stop_to_decision_s: float = Field(ge=0, allow_inf_nan=False)   # recording ended -> result shown
    click_to_decision_s: float = Field(ge=0, allow_inf_nan=False)  # "record" clicked -> result shown


class DeleteResponse(BaseModel):
    user_id: int
    deleted: dict[str, int]


class ScenarioStats(BaseModel):
    scenario: str
    n_attempts: int
    n_accepted: int
    accept_rate: float | None = None
    n_scored: int
    score_mean: float | None = None
    score_median: float | None = None
    latency_mean_s: float | None = None
    reject_reasons: dict[str, int]


class StatsResponse(BaseModel):
    user_id: int | None = None
    n_attempts: int
    scenarios: list[ScenarioStats]


class QualityHints(BaseModel):
    """Client-side recording hints (api.quality_hints); never used in any decision."""
    min_rms_dbfs: float
    clip_level: float
    max_clip_fraction: float
    min_seconds_challenge: float
    min_seconds_enroll: float


class PinPolicy(BaseModel):
    """Active PIN rules (auth.pin + admin length settings); never the list of rejected PINs."""
    min_length: int
    max_length: int
    reject_repeated: bool
    reject_sequential: bool
    reject_common: bool     # auth.pin.rejected is non-empty


class HealthResponse(BaseModel):
    status: str
    speaker_model: str
    threshold: float
    threshold_source: str
    asr_model: str
    replay_enabled: bool
    audio_bits_per_second: int
    quality_hints: QualityHints
    min_enroll_speech_seconds: float   # server-enforced enrollment minimum (VAD speech)
    scenarios: list[str]
    csrf_header: str        # name only: the server checks presence, a cross-site page cannot set it
    pin_policy: PinPolicy


# Auth / admin request bodies. Secrets are SecretStr: hidden in repr, logs and tracebacks.

class LoginStartRequest(BaseModel):
    login: str


class LoginStartResponse(BaseModel):
    nonce: str
    digits: str
    expires_at: float
    ttl_seconds: float


class PinLoginRequest(BaseModel):
    login: str
    pin: SecretStr


class PinChangeRequest(BaseModel):
    current_pin: SecretStr
    new_pin: SecretStr


class AdminLoginRequest(BaseModel):
    login: str
    password: SecretStr


class AdminCreateUserRequest(BaseModel):
    name: str
    pin: SecretStr
    audio_base64: str    # free-speech recording; decoded in memory like /enroll


class EnrollSampleRequest(BaseModel):
    audio_base64: str    # free-speech recording for add-sample / re-enroll, decoded in memory


class EnrollRequestNote(BaseModel):
    note: str | None = None   # admin note on approve / reject (length checked by the service)


class ResetPinRequest(BaseModel):
    new_pin: SecretStr


class LoginResponse(BaseModel):
    authenticated: bool
    user_id: int
    name: str
    method: str
    expires_at: float


class AdminLoginResponse(BaseModel):
    authenticated: bool
    admin_id: int
    login: str
    expires_at: float


class MeResponse(BaseModel):
    kind: str
    id: int
    name: str
    method: str
    expires_at: float
    # users only (GET /auth/me): failed logins between the previous and the current login
    failed_since_last_login: int | None = None
    previous_login_at: float | None = None
