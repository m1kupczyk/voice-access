// UI-only constants. Server limits live in config.yaml and are enforced by the API.

/** PIN pad bounds on the login page; the lowest/highest pin_length_* allowed by auth.settings. */
export const LOGIN_PIN_MIN = 4;
export const LOGIN_PIN_MAX = 12;

/** Delay before leaving the "Dostęp przyznany" screen. */
export const GRANTED_REDIRECT_MS = 1500;

export const PAGE_SIZES = [25, 50, 100] as const;
export const DASHBOARD_DAYS = 14;

/** Paths longer than this are shortened in the middle (full path in the tooltip, copy button). */
export const PATH_MAX_CHARS = 44;

/** Microphone check before recording: level window for the live quality hint. */
export const MIC_CHECK_WINDOW_MS = 1000;

/** localStorage key of the test-mode series start (Unix seconds). */
export const TEST_SERIES_KEY = "va-test-series-since";
