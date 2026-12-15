import type {
  AdminEnrollRequest, AdminEnrollRequests, AdminSettings, AdminStats, AdminUser, AttemptRow, AuditEntry, CreateUserResult, DailySource,
  DeleteUserResult, EnrollSampleResult, EvalTables, Health, LoginChallenge, LoginResponse, Me,
  EnrollRequest, MyAttempt, MyEnrollRequests, MyFiles, SampleRequestResult, OperatorChallenge, Page, SettingKey, TestSeries, VerifyResult,
} from "@/lib/types";

/** Error from the API (status 0 = no connection). `body` keeps extra fields such as next_step. */
export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;
  readonly body: Record<string, unknown>;

  constructor(status: number, detail: string, body: Record<string, unknown> = {}) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
    this.body = body;
  }
}

/** FastAPI `detail`: a string, or a list of validation errors. */
export function detailText(detail: unknown): string {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((d) => (d && typeof d === "object" && "msg" in d ? String((d as { msg: unknown }).msg) : String(d)))
      .join("; ");
  }
  return "";
}

let healthPromise: Promise<Health> | null = null;

async function parse(res: Response): Promise<unknown> {
  const type = res.headers.get("content-type") ?? "";
  if (type.includes("application/json")) return res.json();
  return res.text();
}

async function rawRequest(method: string, path: string, init: RequestInit = {}, csrf?: string): Promise<Response> {
  const headers = new Headers(init.headers);
  if (csrf) headers.set(csrf, "1");
  try {
    return await fetch(path, { ...init, method, headers, credentials: "same-origin" });
  } catch {
    throw new ApiError(0, "network error");
  }
}

async function toResult<T>(res: Response): Promise<T> {
  const data = await parse(res);
  if (!res.ok) {
    const body = data && typeof data === "object" ? (data as Record<string, unknown>) : {};
    throw new ApiError(res.status, detailText(body.detail) || res.statusText, body);
  }
  return data as T;
}

/** /health, fetched once: models, bitrate, quality-hint thresholds, CSRF header name. */
export function getHealth(): Promise<Health> {
  if (!healthPromise) {
    healthPromise = rawRequest("GET", "/health").then((r) => toResult<Health>(r));
    healthPromise.catch(() => {
      healthPromise = null;
    });
  }
  return healthPromise;
}

type Query = Record<string, string | number | boolean | null | undefined>;

function withQuery(path: string, query?: Query): string {
  if (!query) return path;
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(query)) if (v !== undefined && v !== null && v !== "") q.set(k, String(v));
  const s = q.toString();
  return s ? `${path}?${s}` : path;
}

/** Every request carries the CSRF header (required on state-changing calls and GET /challenge). */
async function request<T>(method: string, path: string, opts: { json?: unknown; blob?: Blob; query?: Query } = {}): Promise<T> {
  const { csrf_header } = await getHealth();
  const init: RequestInit = {};
  if (opts.json !== undefined) {
    init.body = JSON.stringify(opts.json);
    init.headers = { "Content-Type": "application/json" };
  } else if (opts.blob) {
    init.body = opts.blob;
    init.headers = { "Content-Type": opts.blob.type || "application/octet-stream" };
  }
  return toResult<T>(await rawRequest(method, withQuery(path, opts.query), init, csrf_header));
}

export function blobToBase64(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(String(r.result).split(",", 2)[1] ?? "");
    r.onerror = () => reject(r.error ?? new Error("read failed"));
    r.readAsDataURL(blob);
  });
}

export const api = {
  // user
  voiceStart: (login: string) => request<LoginChallenge>("POST", "/auth/voice/start", { json: { login } }),
  voiceVerify: (nonce: string, audio: Blob) => request<LoginResponse>("POST", "/auth/voice/verify", { blob: audio, query: { nonce } }),
  pinLogin: (login: string, pin: string) => request<LoginResponse>("POST", "/auth/pin", { json: { login, pin } }),
  logout: () => request<{ logged_out: boolean }>("POST", "/auth/logout"),
  me: () => request<Me>("GET", "/auth/me"),
  myAttempts: (limit: number, offset: number) => request<Page<MyAttempt>>("GET", "/auth/me/attempts", { query: { limit, offset } }),
  changePin: (current_pin: string, new_pin: string) => request<{ changed: boolean }>("POST", "/auth/pin/change", { json: { current_pin, new_pin } }),
  myEnrollRequests: () => request<MyEnrollRequests>("GET", "/auth/me/enroll-requests"),
  requestSample: async (audio: Blob) =>
    request<SampleRequestResult>("POST", "/auth/me/enroll-requests/sample", { json: { audio_base64: await blobToBase64(audio) } }),
  requestReenroll: () => request<EnrollRequest>("POST", "/auth/me/enroll-requests/reenroll"),
  myFiles: () => request<MyFiles>("GET", "/files"),
  /** File body by id from GET /files (errors as ApiError, e.g. 403 in a PIN session). */
  downloadFile: async (id: string): Promise<Blob> => {
    const res = await rawRequest("GET", `/files/${encodeURIComponent(id)}`);
    if (!res.ok) await toResult<never>(res);
    return res.blob();
  },

  // admin
  adminLogin: (login: string, password: string) => request<{ admin_id: number; login: string; expires_at: number }>("POST", "/admin/login", { json: { login, password } }),
  adminLogout: () => request<{ logged_out: boolean }>("POST", "/admin/logout"),
  adminMe: () => request<Me>("GET", "/admin/me"),
  users: () => request<AdminUser[]>("GET", "/admin/users"),
  createUser: async (name: string, pin: string, audio: Blob) =>
    request<CreateUserResult>("POST", "/admin/users", { json: { name, pin, audio_base64: await blobToBase64(audio) } }),
  addSample: async (id: number, audio: Blob) =>
    request<EnrollSampleResult>("POST", `/admin/users/${id}/samples`, { json: { audio_base64: await blobToBase64(audio) } }),
  reenroll: async (id: number, audio: Blob) =>
    request<EnrollSampleResult>("POST", `/admin/users/${id}/reenroll`, { json: { audio_base64: await blobToBase64(audio) } }),
  unlockUser: (id: number) => request<Record<string, unknown>>("POST", `/admin/users/${id}/unlock`),
  resetPin: (id: number, new_pin: string) => request<{ pin_set: boolean }>("POST", `/admin/users/${id}/reset-pin`, { json: { new_pin } }),
  deleteUser: (id: number) => request<DeleteUserResult>("DELETE", `/admin/users/${id}`),
  enrollRequests: (query: Query) => request<AdminEnrollRequests>("GET", "/admin/enroll-requests", { query }),
  approveRequest: (id: number, note: string) =>
    request<AdminEnrollRequest & { n_embeddings: number }>("POST", `/admin/enroll-requests/${id}/approve`, { json: { note: note || null } }),
  rejectRequest: (id: number, note: string) => request<EnrollRequest>("POST", `/admin/enroll-requests/${id}/reject`, { json: { note: note || null } }),
  attempts: (query: Query) => request<Page<AttemptRow>>("GET", "/admin/attempts", { query }),
  /** daily_source null: the server default (first of auth.daily_sources), echoed back as daily_source. */
  stats: (days: number, daily_source: DailySource | null) =>
    request<AdminStats>("GET", "/admin/stats", { query: { days, daily_source, tz_offset_minutes: new Date().getTimezoneOffset() } }),
  testSeries: (user_id: number, since: number | null) => request<TestSeries>("GET", "/admin/test-series", { query: { user_id, since } }),
  evalTables: () => request<EvalTables>("GET", "/admin/eval-tables"),
  settings: () => request<AdminSettings>("GET", "/admin/settings"),
  putSettings: (changes: Partial<Record<SettingKey, number>>) => request<AdminSettings>("PUT", "/admin/settings", { json: changes }),
  audit: (query: Query) => request<Page<AuditEntry>>("GET", "/admin/audit", { query }),

  // operator console (admin session + CSRF)
  operatorChallenge: (user_id: number) => request<OperatorChallenge>("GET", "/challenge", { query: { user_id } }),
  operatorVerify: (user_id: number, nonce: string, scenario: string, audio: Blob) =>
    request<VerifyResult>("POST", "/verify", { blob: audio, query: { user_id, nonce, scenario } }),
};

/** Resets the cached /health (tests). */
export function resetHealthCache(): void {
  healthPromise = null;
}
