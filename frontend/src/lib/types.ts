// Response shapes of the FastAPI backend (src/api). Scores appear only in admin/operator types.

export interface QualityHintThresholds {
  min_rms_dbfs: number;
  clip_level: number;
  max_clip_fraction: number;
  min_seconds_challenge: number;
  min_seconds_enroll: number;
}

/** Active PIN rules served by /health; the list of rejected PINs is never sent. */
export interface PinPolicy {
  min_length: number;
  max_length: number;
  reject_repeated: boolean;
  reject_sequential: boolean;
  /** auth.pin.rejected is non-empty. */
  reject_common: boolean;
}

export interface Health {
  status: string;
  speaker_model: string;
  threshold: number;
  threshold_source: string;
  asr_model: string;
  replay_enabled: boolean;
  audio_bits_per_second: number;
  quality_hints: QualityHintThresholds;
  /** Server-enforced enrollment minimum: seconds of VAD speech (api.min_enroll_speech_seconds). */
  min_enroll_speech_seconds: number;
  scenarios: string[];
  csrf_header: string;
  pin_policy: PinPolicy;
}

export interface LoginChallenge {
  nonce: string;
  digits: string;
  expires_at: number;
  ttl_seconds: number;
}

export interface LoginResponse {
  authenticated: boolean;
  user_id: number;
  name: string;
  method: "voice" | "pin";
  expires_at: number;
}

export type NextStep = "voice" | "pin_required" | "locked";

/** Body of a refused login (no scores): generic reason plus what the client may do next. */
export interface LoginFailure {
  detail: string;
  next_step?: NextStep;
  attempts_remaining?: number;
  locked_until?: number | null;
}

export interface Me {
  kind: "user" | "admin";
  id: number;
  name: string;
  method: string;
  expires_at: number;
  /** Users only: failed logins (voice or PIN) between the previous and the current login. */
  failed_since_last_login?: number | null;
  previous_login_at?: number | null;
}

export interface Page<T> {
  total: number;
  limit: number;
  offset: number;
  items: T[];
}

export interface MyAttempt {
  id: number;
  created_at: number;
  method: "voice" | "pin";
  granted: boolean;
}

export type AuthState = "active" | "pin_required" | "locked";

export interface AdminUser {
  id: number;
  name: string;
  created_at: number;
  auth_state: AuthState;
  voice_failures: number;
  pin_failures: number;
  locked_until: number | null;
  has_pin: boolean;
  n_embeddings: number;
  last_attempt_at: number | null;
  last_attempt_kind: "voice" | "pin" | null;
}

export interface AttemptRow {
  kind: "voice" | "pin";
  id: number;
  user_id: number;
  user_name: string;
  created_at: number;
  accepted: number;
  scenario: string | null;
  source: string | null;
  reject_reason: string | null;
  expected: string | null;
  recognized: string | null;
  digits_ok: number | null;
  score: number | null;
  threshold: number | null;
  score_ok: number | null;
  cm_score: number | null;
  cm_threshold: number | null;
  cm_ok: number | null;
  latency_s: number | null;
  git_commit: string | null;
  event: string | null;
}

export interface Rate {
  k: number;
  n: number;
  rate: number | null;
  ci: [number, number] | null;
}

export interface Histogram {
  edges: number[];
  counts: Record<string, number[]>;
}

export interface DailyCount {
  date: string;
  voice_accepted: number;
  voice_rejected: number;
  pin_accepted: number;
  pin_rejected: number;
}

export type DailySource = "all" | "login" | "operator";

export interface AdminStats {
  note: string;
  rate_ci_level: number;
  /** Rates with fewer attempts are shown as "k/n (za mało prób)" (auth.rate_min_n). */
  rate_min_n: number;
  daily_source: DailySource;
  n_attempts: number;
  voice_login: Rate;
  logins: { voice: number; pin: number; pin_fallback_rate: Rate };
  pin_attempts: { ok: number; failed: number };
  pin_required: number;
  lockouts: number;
  cm_rejections: Rate;
  thresholds: { speaker: number; cm: number | null };
  histograms: { speaker_score: Histogram; cm_score: Histogram };
  daily: DailyCount[];
}

export interface SettingsRange {
  min: number;
  max: number;
}

export type SettingKey =
  | "voice_max_attempts"
  | "pin_max_attempts"
  | "lock_minutes"
  | "session_ttl_minutes"
  | "pin_length_min"
  | "pin_length_max";

export interface AdminSettings {
  values: Record<SettingKey, number>;
  defaults: Record<SettingKey, number>;
  ranges: Record<SettingKey, SettingsRange>;
  biometric: {
    speaker_model: string;
    speaker_threshold: number;
    threshold_source: string;
    asr_model: string;
    replay_enabled: boolean;
    cm_threshold: number | null;
    cm_model_path: string | null;
    challenge_ttl_seconds: number;
    digit_string_length: number;
  };
  changed?: SettingKey[];
}

export interface AuditEntry {
  id: number;
  created_at: number;
  admin_id: number | null;
  admin_login: string | null;
  action: string;
  target: string | null;
  old_value: unknown;
  new_value: unknown;
}

export interface OperatorChallenge {
  user_id: number;
  nonce: string;
  digits: string;
  expires_at: number;
  ttl_seconds: number;
}

export interface VerifyResult {
  user_id: number;
  accepted: boolean;
  decision: string;
  scenario: string;
  reject_reason: string | null;
  asr: { text: string; recognized: string; expected: string; digits_ok: boolean; latency_s: number };
  speaker: { model_name: string; score: number; threshold: number; score_ok: boolean; latency_s: number };
  replay: { enabled: boolean; score: number | null; threshold: number | null; cm_ok: boolean };
  attempt_id: number;
}

export interface TestSeries {
  user_id: number;
  since: number | null;
  targets: Record<string, number>;
  counts: Record<string, number>;
}

export type Direction = "higher_better" | "lower_better" | "neutral";

/**
 * One cell of a stored thesis table (tables.json schema 2). `text` is the cell as in md/tex/docx;
 * `main`, `sub` and `interval` are pieces of it, already formatted by src.eval.thesis_tables.
 * `raw` holds stored values in display units (percent for rates and CIs); used only to place
 * marks (interval bars, chart bars), never shown re-formatted.
 */
export interface EvalCell {
  text: string;
  kind: "text" | "count" | "number" | "rate" | "kn";
  main: string;
  unit: string;
  sub: string | null;
  interval: string | null;
  interval_kind: "ci" | "range" | null;
  raw: Record<string, number | string> | null;
  direction: Direction;
  measure: string | null;
  source: string | null;
  key: string | null;
}

export interface EvalColumn { id: string; label: string; direction: Direction | null; measure: string | null; merged_into: string | null }
export interface EvalRowMeta { id: string; direction: Direction | null; measure: string | null; group: "primary" | "control" | null }
export interface EvalCellRef { row: string; col: string }
export interface EvalChart {
  id: string;
  title: string;
  unit: string;
  series: { id: string; label: string }[];
  categories: { label: string; cells: Record<string, EvalCellRef> }[];
}

/** One stored thesis table (results/thesis/<run>/tables.json); cells are already formatted. */
export interface EvalTable {
  key: string;
  caption: string;
  header: string[];
  rows: string[][];
  align: string;
  sources: string[];
  ci_method: string;
  notes: string[];
  section?: string;
  columns?: EvalColumn[];
  row_meta?: EvalRowMeta[];
  cells?: EvalCell[][];
  charts?: EvalChart[];
}

export interface EvalSection { id: string; title: string; intro: string; tables: string[]; measures: string[]; how_to_read: string[] }
export interface EvalGlossaryItem { id: string; term: string; definition: string }
export interface EvalHighlight {
  id: string;
  label: string;
  table: string;
  row: string;
  col: string;
  measure: string | null;
  cell: EvalCell;
  source: string | null;
  key: string | null;
}

export interface EvalTables {
  path: string;
  content: {
    experiment: string;
    git_commit: string | null;
    git_dirty: boolean;
    schema_version?: number;
    default_language: string;
    tables: Record<string, EvalTable[]>;
    sections?: Record<string, EvalSection[]>;
    glossary?: Record<string, EvalGlossaryItem[]>;
    highlights?: Record<string, EvalHighlight[]>;
  };
}

export interface CreateUserResult {
  user_id: number;
  name: string;
  model_name: string;
  n_embeddings: number;
  audio_seconds: number;
  speech_seconds: number;
  /** Quality reasons that did not reject the recording (codes, see lib/errors.ts). */
  quality_warnings: string[];
  pin_set: boolean;
}

/** POST /admin/users/{id}/samples and /reenroll (removed: re-enroll only). */
export interface EnrollSampleResult {
  user_id: number;
  name: string;
  model_name: string;
  n_embeddings: number;
  audio_seconds: number;
  speech_seconds: number;
  /** Quality reasons that did not reject the recording (codes, see lib/errors.ts). */
  quality_warnings: string[];
  removed?: number;
}

export interface DeleteUserResult {
  user_id: number;
  deleted: Record<string, number>;
  warning: string;
}

export type EnrollRequestKind = "add_sample" | "reenroll";
export type EnrollRequestStatus = "pending" | "approved" | "rejected" | "expired";

/** User view of an enrollment request (no score, threshold or embedding). */
export interface EnrollRequest {
  id: number;
  kind: EnrollRequestKind;
  status: EnrollRequestStatus;
  created_at: number;
  expires_at: number;
  decided_at: number | null;
  note: string | null;
}

export interface MyEnrollRequests {
  /** False in a PIN session: a sample can be added only in a session opened by voice. */
  /** False in a session opened with a PIN. */
  can_request: boolean;
  expire_hours: number;
  /** Requests per user in any 24 h (both kinds); more -> 429. */
  max_per_day: number;
  pending: EnrollRequest | null;
  items: EnrollRequest[];
}

/** Sample request response: a rejected sample is a failed voice attempt (as a refused login). */
export interface SampleRequestResult extends EnrollRequest {
  next_step?: NextStep;
  attempts_remaining?: number;
  locked_until?: number | null;
}

export interface AdminEnrollRequest extends EnrollRequest {
  user_id: number;
  user_name: string;
  model_name: string | null;
  score: number | null;
  threshold: number | null;
  /** Replay CM of the sample; null when the CM is disabled. */
  cm_score: number | null;
  cm_threshold: number | null;
  /** Failed check of an immediately rejected sample (speaker | replay_cm); admin view only. */
  reject_reason: string | null;
  speech_seconds: number | null;
  session_method: string;
  decided_by: number | null;
  decided_by_login: string | null;
}

export interface AdminEnrollRequests extends Page<AdminEnrollRequest> {
  /** Pending requests in total (all users), for the navigation badge. */
  pending: number;
}

/** POST /attempt-timing: seconds measured by the browser, statistics only. */
export interface AttemptTiming {
  nonce: string;
  recording_s: number;
  request_s: number;
  stop_to_decision_s: number;
  click_to_decision_s: number;
}
