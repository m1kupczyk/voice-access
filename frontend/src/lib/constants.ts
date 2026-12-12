// UI-only constants. Server limits live in config.yaml and are enforced by the API.

/** PIN pad bounds on the login page; the lowest/highest pin_length_* allowed by auth.settings. */
export const LOGIN_PIN_MIN = 4;
export const LOGIN_PIN_MAX = 12;

/** Delay before leaving the "Dostęp przyznany" screen. */
export const GRANTED_REDIRECT_MS = 1500;

export const PAGE_SIZES = [25, 50, 100] as const;
export const DASHBOARD_DAYS = 14;
