# voice-access

Voice-biometric access control prototype, built for an engineering thesis.

- **Speaker verification:** pretrained ECAPA-TDNN (SpeechBrain, cosine scoring) compared with an
  MFCC + GMM-UBM baseline on VoxCeleb1-O.
- **Text-dependent check:** random digit challenge, transcribed with Whisper `small` (Polish) and
  matched against the challenge.
- **Replay countermeasure:** LFCC features with a GMM pair and an SVM, evaluated on an own
  replay corpus with confound controls.
- **Prototype:** FastAPI + SQLite service (enroll, challenge, verify) with a browser UI; voice
  login with PIN fallback, lockout and an admin API.
- **Evaluation:** FAR/FRR/EER, minDCF, DET/ROC curves, dev-to-eval threshold transfer and
  confidence intervals.

Design decisions, stages and the progress checklist are in [`PLAN.md`](PLAN.md).

## Setup

Requirements: macOS or Linux, Python 3.11, `ffmpeg` on `PATH` (Whisper and the API decode audio with it). Everything runs on CPU
(`device: cpu`, `runtime.num_threads: 1` in `config.yaml`, so runs are bit-reproducible).

```bash
brew install ffmpeg            # or your system package manager
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock.txt   # exact versions; requirements.txt lists top-level packages unpinned
pytest -q
```

Pretrained models are downloaded on first use; nothing is bundled:

- ECAPA-TDNN: `EncoderClassifier.from_hparams` (`src/models/ecapa.py`) fetches
  `ecapa.model_source` (`speechbrain/spkrec-ecapa-voxceleb`) from the Hugging Face Hub into
  `ecapa.savedir` (`pretrained_models/spkrec-ecapa-voxceleb`, gitignored).
- Whisper: `whisper.load_model(asr.model)` (`src/challenge/asr.py`) downloads `small` into
  Whisper's default cache (`~/.cache/whisper`).

All parameters, paths, seeds and thresholds are in [`config.yaml`](config.yaml).

## Data

No dataset and no own audio is in this repository. Download the public sets yourself and place them
at the paths from `config.yaml`:

| Dataset | Use | Source | Path (`config.yaml`) |
|---|---|---|---|
| VoxCeleb1 test + cleaned VoxCeleb1-O trial list (`veri_test2.txt`) | Speaker verification (stages 1-3) | [VoxCeleb1](https://www.robots.ox.ac.uk/~vgg/data/voxceleb/vox1.html) (registration required) | `paths.voxceleb1_root`: `data/raw/voxceleb1/idXXXXX/<video>/<n>.wav`; `paths.voxceleb1_trials`: `data/raw/voxceleb1/veri_test2.txt` |
| LibriSpeech train-clean-100 | GMM-UBM background data | [OpenSLR 12](https://www.openslr.org/12) | `gmm.librispeech_root`: `data/librispeech/LibriSpeech/train-clean-100` |
| Common Voice Single Word Target Segment 7.0, Polish | Digit challenge, impostors (stages 4-5) | [Mozilla Common Voice datasets](https://commonvoice.mozilla.org/datasets) | `common_voice.root`: `data/raw/common_voice_sw/cv-corpus-7.0-singleword/pl` (`validated.tsv`, `clips/`) |

Check VoxCeleb1 against the trial list and build manifests with `python -m src.data.voxceleb`.

- **Common Voice is never re-shared.** The dataset terms forbid re-sharing and attempts to identify
  speakers, so only derived metrics are committed, never clips, transcripts or `client_id` mappings.
- **The own corpus is private.** The own recordings (`spk01`: two sessions plus 12 replay sets) stay
  on the author's machine and are not distributed. Collection follows
  [`RECORDING_PROTOCOL.md`](RECORDING_PROTOCOL.md) with a signed consent form (template:
  [`docs/consent_form.md`](docs/consent_form.md)); signed forms are kept offline. Own-corpus
  commands below therefore only run with your own recordings in `data/raw/own/`
  (`python -m src.data.record`, `python -m src.data.record_replay`, then `python -m src.data.own`).
  That corpus is closed; the planned multi-speaker series `multi1` uses `--series multi1` and its own
  directory ([protocol](RECORDING_PROTOCOL.md#seria-multi1), [analysis plan](docs/ANALYSIS_PLAN.md),
  [requirements](docs/REQUIREMENTS.md)); only aggregate metrics of it will be published.

## Commands

Run from the repository root with `.venv` activated. Every experiment accepts `--config`,
`--run-id` and `--seed`; outputs go to `results/<experiment>/<run_id>/`.

```bash
# Stages 1-2: speaker verification on VoxCeleb1-O
python -m src.eval.run_sv --system gmm --seed 1 --run-id gmm_seed1   # seeds 1-5 -> gmm_seed1..5
python -m src.eval.run_sv --system ecapa --run-id full_seed1234
# smoke test: python -m src.eval.run_sv --system ecapa --max-trials 200

# Stage 3: EER, minDCF, bootstrap CIs, DET/ROC (runs listed in eval.report.systems)
python -m src.eval.report [--overwrite]

# Stage 4: random digits + Whisper + ECAPA
python -m src.eval.run_challenge --corpus cv --run-id cv_full_seed1234
python -m src.eval.run_challenge --corpus cv --run-id cv_full_ci_seed1234   # same settings, adds exact CIs
python -m src.eval.run_challenge --corpus own \
    --threshold-from results/challenge/cv_full_seed1234/metrics.json --run-id own_spk01_seed1234

# Stage 5: replay countermeasure (own corpus); confound controls via --set
python -m src.eval.run_replay --run-id own_spk01_primary_seed1234
python -m src.eval.run_replay --run-id own_spk01_ctrl_hp_noc0_seed1234 \
    --set antispoof.replay.highpass_hz=120 features.lfcc.drop_c0=true
python -m src.eval.run_replay --run-id own_spk01_ctrl_hp_speech_aligned_seed1234 \
    --detectors gmm svm shortcut \
    --set antispoof.replay.highpass_hz=120 antispoof.replay.align_crop=speech
python -m src.eval.run_replay --run-id own_spk01_ctrl_nonspeech_seed1234 \
    --detectors gmm svm shortcut \
    --set antispoof.replay.align_crop=nonspeech antispoof.replay.vad=false
python -m src.eval.run_replay --run-id own_spk01_ctrl_shortcut_seed1234 --detectors shortcut

# Stage 5: system-level acceptance (CM + digits + speaker), CM off vs on
python -m src.eval.run_system --replay-run results/replay/own_spk01_ctrl_hp_noc0_seed1234 \
    --run-id own_spk01_cm_hp_noc0_seed1234

# Stage 6: API -> http://127.0.0.1:8000/ (Polish UI, microphone in the browser)
python -m src.api.main

# Live attempt statistics from the API database (operator-labelled blocks by attempt id)
python -m src.eval.live_stats --out results/live/test2/ \
    --block genuine:1-21 --block wrong_digits:22-26 --block replay_A:27-31 --block replay_B:32-52
python -m src.eval.live_stats --out results/live/test2/excl41/ --exclude 41 \
    --block genuine:1-21 --block wrong_digits:22-26 --block replay_A:27-31 --block replay_B:32-52
```

```bash
# Checks before the series multi1 (results/enroll_quality, results/slow_attempts, results/regression)
python -m src.eval.enroll_quality --run-id <id>            # voice-consistency threshold (LibriSpeech), ~10 min
python -m src.eval.slow_attempts --run-id <id> --gaps 15 47  # start-up, repeated ASR text, pauses
python -m src.eval.resource_usage watch --run-id <id> --seconds 120   # CPU / RAM of the running API
python -m src.eval.score_snapshot run --run-id <id> --part asr     # and --part scores, then:
python -m src.eval.score_snapshot report --run-id <id> --compare <earlier id>

# Series multi1: whole analysis, requirements table (docs/ANALYSIS_PLAN.md); simulation of the bounds, ~2 min
python -m src.eval.series_analysis --series multi1 --run-id multi1_main
python -m src.eval.requirements_table --series multi1 --run-id multi1_requirements \
    --analysis results/series_analysis/multi1_main
python -m src.eval.criteria_simulation --run-id multi1_coverage_simulation
python -m src.eval.criteria_simulation --far-rules --run-id multi1_far_rule_comparison   # ~3 min

# All local data of one person of a series: preview, then deletion after typing the identifier
python -m src.data.delete_person --series multi1 --speaker spk02 [--delete]
```

The exact settings of every run are in its `config.yaml` copy (see below). The other control runs in
the results table use the same `--set` keys (`highpass_hz`, `align_crop`, `features.lfcc.drop_c0`).
Tests: `pytest -q`; lint: `ruff check src tests`.

## API

`python -m src.api.main` serves http://127.0.0.1:8000/. Audio is the raw request body, decoded in
memory. Once: create the key that encrypts the voice templates (`api.template_encryption.key_file`,
outside the repository; keep an offline copy apart from the database copies, see
[`docs/SECURITY.md`](docs/SECURITY.md)) and the first admin (password via `getpass`):

```bash
python -m src.api.admin init-key
python -m src.api.admin create-admin --name <name>
```

A database from before the encryption is converted with `python -m src.api.admin encrypt-db` (keeps a
plaintext backup next to it; delete it yourself). Until then the server refuses to start.
`--config PATH` runs the API, `src.api.admin`, `src.api.relabel` and `src.eval.live_stats` on another
config, e.g. a rehearsal; it must have its own `api.db_path` and key file. `/docs`, `/redoc` and
`/openapi.json` are off unless `api.docs_enabled` is true.

Sessions are HttpOnly, SameSite=Strict cookies (`auth.session`); every state-changing `/auth/*`
and `/admin/*` request (and admin-only `/enroll`, `DELETE /users/{id}`, `/challenge`, `/verify`) must send the header
`X-Voice-Access: 1` (`auth.csrf_header`). Errors are generic; login responses carry no scores.

| Endpoint | Access | Purpose |
|---|---|---|
| `GET /health` | public | models, threshold, CM status |
| `GET /challenge`, `POST /verify` | admin + CSRF | operator console / live tests only (scores; unchanged decision) |
| `POST /auth/voice/start` `{login}` | public | login challenge if the account is active |
| `POST /auth/voice/verify?nonce=` (audio body) | public | verify; accept -> session, reject -> counter; `next_step`, `attempts_remaining` (no scores) |
| `POST /auth/pin` `{login, pin}` | public | PIN fallback, only after `voice_max_attempts` voice rejections |
| `POST /attempt-timing` (`{nonce, recording_s, request_s, stop_to_decision_s, click_to_decision_s}`) | public + CSRF | times measured by the browser, once per attempt, range-checked; statistics only, always 204 when plausible |
| `POST /auth/logout`, `GET /auth/me`, `GET /auth/me/attempts`, `POST /auth/pin/change` | user session | session (with failed logins since the last login), own login history (no scores), PIN change (needs the current PIN and a voice session) |
| `GET /auth/me/enroll-requests` | user session | own enrollment requests (status, admin note; no scores), `can_request` (voice session) |
| `POST /auth/me/enroll-requests/sample` (`{audio_base64}`) | user session (voice) + CSRF | request one more sample: PIN session -> 403; < `api.min_enroll_speech_seconds` -> 422; checks of `/verify` without digits (ECAPA vs the current template AND CM if enabled) failed -> rejected at once with a generic note, counted as a failed voice attempt (lockout as for login); else pending (embedding only); one pending request per user (409); `auth.enroll_requests.max_per_day` per 24 h (429) |
| `POST /auth/me/enroll-requests/reenroll` | user session (voice) + CSRF | request an in-person re-enrollment (no recording) |
| `POST /admin/login`, `/admin/logout`, `GET /admin/me` | admin | admin session |
| `GET/POST /admin/users` (`{name, pin, audio_base64}`) | admin | list; create + enroll + set PIN |
| `POST /admin/users/{id}/samples` (`{audio_base64}`) | admin + CSRF | add one enrollment embedding (template = mean); audited |
| `POST /admin/users/{id}/reenroll` (`{audio_base64}`) | admin + CSRF | replace the user's embeddings of the served model with one new one; approves the user's pending re-enrollment request; audited |
| `GET /admin/enroll-requests?status=&limit=&offset=` | admin | enrollment requests (date, kind, session method, score / threshold, CM score / threshold, failed check, speech seconds, decision) and the pending count |
| `POST /admin/enroll-requests/{id}/approve`, `/reject` (`{note}`) | admin + CSRF | approve a sample request (embedding appended, same code as `/samples`) / reject either kind with a note; re-enrollment requests are approved only by `/reenroll`; audited |
| `POST /admin/users/{id}/unlock`, `/reset-pin`; `DELETE /admin/users/{id}` | admin | unlock, new PIN, delete (cascade warning) |
| `GET /admin/attempts`, `/admin/stats`, `/admin/audit` | admin | voice + PIN log (filters, `source=pre_migration`, paging), live stats (`daily_source=login\|operator\|all`), audit |
| `GET /admin/test-series?user_id=&since=`, `GET /admin/eval-tables` | admin | test-mode series counter (`auth.test_series.targets`); stored thesis tables (`api.eval_tables_json`, read-only) |
| `GET/PUT /admin/settings` | admin | lockout / session / PIN-length policy; thresholds read-only |
| `POST /enroll`, `DELETE /users/{id}`, `GET /stats`, `/stats.csv` | admin | legacy enrollment, deletion, live statistics |

Lockout: `voice_max_attempts` rejected voice attempts -> PIN required; `pin_max_attempts` wrong
PINs -> locked for `lock_minutes` (0 = until admin unlock). Expired challenges do not count.
A session opened with a PIN lasts `auth.session.pin_ttl_minutes` (5) and cannot change the PIN or send
enrollment requests (403). New PINs must not be one repeated digit, a run of digits or on a short list of
common PINs (`auth.pin`).
A recording without speech (e.g. a muted microphone) gets 400 with a readable message: no attempt is
logged or counted, but the challenge is used up. In enrollment it is logged as `no_speech`.
Defaults and allowed ranges: `auth.settings` in `config.yaml`.
New PINs need at least 6 digits by default; shorter ones set earlier keep working.
Every way of adding a template (`/enroll`, `POST /admin/users`, `/samples`, `/reenroll`, a user's sample
request) passes the same quality check (`api.enroll_quality`): at least
`api.min_enroll_speech_seconds` of speech, level, clipping, noise and one voice throughout. A clearly
faulty recording gets 422 with `reasons`; a doubtful one is accepted with `quality_warnings`. The
outcome is logged without audio or embedding (`enroll_attempts`, counts in `/admin/stats` and
`live_stats`). The level, clipping and noise limits rest on 2 recordings of one speaker, so
enrollment is still supervised by the admin at the station. Users can only
request, in a voice session, a sample (passes verification, admin approves; pending requests expire after
`auth.enroll_requests.expire_hours`) or an in-person re-enrollment. Design and security notes
(the PIN is the weakest factor): `PLAN.md`, section 8.

## Frontend

`frontend/` is a React + Vite + TypeScript (strict) single-page app: Tailwind CSS, shadcn/ui
components (copied into `src/components/ui`), lucide-react, Recharts, TanStack Query, React Router.
No CDN or remote fonts, so it works offline. Requires Node.js and npm.

```bash
cd frontend
npm ci              # exact versions from package-lock.json
npm run build       # -> frontend/dist (gitignored)
```

`python -m src.api.main` then serves the app at http://127.0.0.1:8000/ (`api.frontend_dist`;
client-side routes fall back to `index.html`, API routes are unchanged). Without a build, `/` shows
how to build it. Dev mode with hot reload (Vite proxies the API to 127.0.0.1:8000):

```bash
cd frontend
npm run dev         # http://localhost:5173/
```

Checks: `npm run typecheck`, `npm run lint`, `npm test` (vitest), `npm run build`.

| Page | Path | Purpose |
|---|---|---|
| Login | `/` | microphone check; login -> challenge digits with TTL countdown -> recording -> "Dostęp przyznany / odmówiony" with attempts left; PIN pad after the voice limit; lock screen with countdown or "skontaktuj się z administratorem" |
| Account | `/konto` | failed logins since the last login, own access history (no scores), PIN change and "Wzorzec głosu" (request a sample or re-enrollment, request status), both only after a voice login, with an explanation in a PIN session; logout |
| Admin login | `/panel/login` | admin login + password |
| Pulpit | `/panel` | KPIs (`k/n (za mało prób)` below `auth.rate_min_n`), attempts per day by outcome (source switch), speaker and CM score histograms with thresholds |
| Użytkownicy | `/panel/uzytkownicy` | status, missing-PIN warning, unlock, reset / set PIN, delete (cascade warning) |
| Nowy użytkownik | `/panel/uzytkownicy/nowy` | enrollment wizard: name, free speech, PIN, confirm |
| Wnioski | `/panel/wnioski` | users' enrollment requests (pending count in the menu): approve / reject with a note; re-enrollment via "Zarejestruj od nowa" |
| Próby | `/panel/proby` | voice + PIN attempts, checks Mówca / Cyfry / CM, source incl. "Sprzed migracji", filters, paging, CSV export |
| Wyniki ewaluacji | `/panel/wyniki` | thesis tables from `api.eval_tables_json` (`tables.json`), with sources; read-only |
| Ustawienia | `/panel/ustawienia` | lockout / session / PIN-length limits; biometric thresholds read-only |
| Dziennik zmian | `/panel/dziennik` | audit log (values as `key: value`) |
| Tryb testowy | `/panel/test` | operator console (`/challenge` + `/verify`, scenario label, the three checks with scores, series counter vs `auth.test_series.targets`); live tests run here |

All pages share one recorder: same `getUserMedia` constraints (no echo cancellation, noise
suppression or AGC, mono), bitrate from `/health`, format fallbacks webm/ogg opus, mp4, webm; live
level meter, waveform, timer, cancel; client-side hints (too quiet, clipping, too short) with
thresholds from `api.quality_hints`, never used in decisions; for enrollment, "too short" uses
the server minimum `api.min_enroll_speech_seconds` (`min_seconds_enroll` is only the recommended length shown in the wizard). Light/dark theme (system default).

## Zrzuty ekranu

Polish UI, account `spk01`, local API at http://127.0.0.1:8000/. No passwords, PINs or e-mail
addresses are visible.

**User**

| | |
|---|---|
| ![Login with microphone check](docs/screenshots/01_login_mic_check.png) Login with microphone level check | ![Challenge digits](docs/screenshots/02_challenge_digits.png) Challenge digits with TTL countdown |
| ![Recording](docs/screenshots/03_challenge_recording.png) Recording: waveform, level meter, timer | ![Access granted](docs/screenshots/04_access_granted.png) Access granted |
| ![Access denied](docs/screenshots/06_access_denied.png) Access denied, voice attempts left | ![PIN login](docs/screenshots/07_pin_login.png) PIN pad after the voice limit |
| ![Account after voice login](docs/screenshots/05_account_voice_login.png) Account: access history, PIN change | ![Failed logins warning](docs/screenshots/09_account_failed_logins.png) Failed logins since the last login |
| ![Voice template](docs/screenshots/22_account_voice_template.png) Account: voice template | ![Account, dark theme](docs/screenshots/29_account_dark.png) Account, dark theme |

**Admin panel**

| | |
|---|---|
| ![Dashboard](docs/screenshots/11_admin_dashboard.png) Pulpit: KPIs, attempts per day | ![Score histograms](docs/screenshots/23_admin_score_histograms.png) Score histograms |
| ![Attempts](docs/screenshots/10_admin_attempts.png) Próby: Mówca / Cyfry / CM checks | ![Users and samples](docs/screenshots/24_admin_users_samples.png) Users and enrolment samples |
| ![Requests](docs/screenshots/25_admin_requests.png) Requests | ![Settings](docs/screenshots/26_admin_settings.png) Settings |
| ![Test mode](docs/screenshots/27_admin_test_mode.png) Test mode | ![Dashboard, dark theme](docs/screenshots/28_admin_dashboard_dark.png) Dashboard, dark theme |

**Evaluation results** (Wyniki ewaluacji, read-only `results/thesis/tables_v5/tables.json`)

![Evaluation highlights](docs/screenshots/12_eval_highlights.png)

Tables:
[T1](docs/screenshots/13_eval_t1.png),
[T2a](docs/screenshots/14_eval_t2a.png),
[T2b](docs/screenshots/15_eval_t2b.png),
[T2c](docs/screenshots/16_eval_t2c.png),
[T3a](docs/screenshots/17_eval_t3a.png),
[T3b](docs/screenshots/18_eval_t3b.png),
[T4](docs/screenshots/19_eval_t4.png),
[T5](docs/screenshots/20_eval_t5.png),
[T6](docs/screenshots/21_eval_t6.png).

## Results

Metric values are not repeated here; they are in the files below and quoted with their paths in
[`PLAN.md`](PLAN.md).

| Thesis result | Directory |
|---|---|
| GMM-UBM on VoxCeleb1-O, 5 seeds | `results/gmm/gmm_seed1` … `results/gmm/gmm_seed5` |
| ECAPA-TDNN on VoxCeleb1-O | `results/ecapa/full_seed1234` |
| GMM vs ECAPA: EER, minDCF, CIs, DET/ROC figures | `results/eval/sv_report` |
| Digit challenge on Common Voice SW (ASR accuracy, latency, short-utterance EER, attacks, threshold transfer, exact CIs) | `results/challenge/cv_full_ci_seed1234` (rerun of `cv_full_seed1234` on a clean tree: identical scores and non-latency metrics, bit-identical threshold; the API threshold and the own-corpus run still reference `cv_full_seed1234`) |
| Digit challenge on own corpus (`spk01`, real conditions) | `results/challenge/own_spk01_seed1234` |
| Replay CM, primary configuration | `results/replay/own_spk01_primary_seed1234` |
| Replay CM, confound-controlled (high-pass + speech-only aligned cut, offline) | `results/replay/own_spk01_ctrl_hp_speech_aligned_seed1234` |
| Replay CM, deployable (high-pass + no c0; served by the API) | `results/replay/own_spk01_ctrl_hp_noc0_seed1234` |
| Replay CM controls: high-pass, speech-only, non-speech-only, shortcut baseline, aligned + no c0 | `results/replay/own_spk01_ctrl_highpass_seed1234`, `..._ctrl_speech_aligned_seed1234`, `..._ctrl_nonspeech_seed1234`, `..._ctrl_shortcut_seed1234`, `..._ctrl_hp_speech_aligned_noc0_seed1234` |
| System-level acceptance (genuine / impostor / replay), CM off vs on | `results/system/own_spk01_cm_primary_seed1234`, `results/system/own_spk01_cm_hp_speech_aligned_seed1234`, `results/system/own_spk01_cm_hp_noc0_seed1234` |
| Live test 1 (API, no CM) | `results/live/test1` |
| Live test 2 (API, deployable CM), with invalid-attempt exclusion variants | `results/live/test2`, `results/live/test2/excl33`, `results/live/test2/excl41` |
| Thesis tables T1-T6 generated from the results above: `tables.md`, `tables.tex` (booktabs), `tables.docx` (Word, Polish captions, decimal comma), `tables.json` (admin page "Wyniki ewaluacji": formatted and raw cell values, direction, source per cell, sections, glossary, highlights) | `results/thesis/tables_v5` (md, tex and docx identical to `tables_v4`; `tables.json` differs from `tables_v4` only in highlights; md and tex identical to `tables_v3` and `tables_v2`; `python -m src.eval.thesis_tables --out results/thesis/<run_id>/`) |

### Reproducibility

Each run directory is written by `src/repro.py` and contains `metrics.json`, `scores.csv` (where
applicable), `config.yaml` (the exact config used, including `--set` overrides and `seed`) and
`run_info.json` (`seed`, `num_threads`, `git_commit`, `git_dirty`, `git_dirty_files`; dirty files
under `results/` are ignored). Runs that predate the `git_dirty` field do not have it. Live
statistics carry `git_commit` in `stats.json`.

Recorded commits, checked against the published `main` history:

| Runs | `git_commit` | On `main` |
|---|---|---|
| `replay/*` (except `*_noc0`), `system/own_spk01_cm_primary_seed1234`, `system/own_spk01_cm_hp_speech_aligned_seed1234` | `6de52ce` | yes |
| `replay/own_spk01_ctrl_hp_noc0_seed1234`, `replay/own_spk01_ctrl_hp_speech_aligned_noc0_seed1234` | `2238e5e` | yes |
| `system/own_spk01_cm_hp_noc0_seed1234` | `d3d3511` | yes |
| `live/test2` (all three `stats.json`) | `689d0a6` | yes |
| `challenge/cv_full_ci_seed1234` | `07da11a` | yes |
| `thesis/tables_v2` | `368d55f` | yes |
| `thesis/tables_v3` | `269d8dd` | yes |
| `thesis/tables_v4` | `d4929f3` | yes |
| `thesis/tables_v5` | `5d438d5` | yes |
| `gmm/gmm_seed1..5` | `9378e65` | no |
| `ecapa/full_seed1234` | `e5b71b8` | no |
| `eval/sv_report` | `49a9fe7` | no |
| `challenge/cv_full_seed1234` | `37742b1` | no |
| `challenge/own_spk01_seed1234` | `a7e4dc7` | no |
| `live/test1` | `695b16a` | no |

Hashes marked "no" refer to an earlier local history, before the history was rewritten, and are
not available on GitHub. For those runs the saved `config.yaml` copy is the reference.

## Privacy

- The API stores **embeddings only**, encrypted with AES-256-GCM; the key is a file outside the
  database and the repository. The rest of the SQLite database (`api.db_path`: users, challenges, attempt
  scores/decisions, enrollment log, audit log) is not encrypted. What this protects against and what
  not: [`docs/SECURITY.md`](docs/SECURITY.md). Uploaded audio is decoded in memory and
  never written to disk (tested in `tests/test_api.py`).
- PINs and admin passwords are stored only as argon2id hashes and session tokens only as SHA-256
  digests; none of them is logged (tested in `tests/test_auth.py`).
- Raw audio is never committed. `.gitignore` excludes `*.wav`, `*.flac`, `*.m4a`, `*.mp3`, `/data/`,
  `*.db`, `pretrained_models/` and `.venv/`.
- `src.data.delete_person` removes one person's data after a withdrawn consent; deleting the account in
  the panel alone does not (recordings, attempts on other accounts, database copies, audit names).
- Own speakers are pseudonymized (`spkNN`); the name-to-ID key sheet and consent forms are kept offline.

## Limitations

- **Single own speaker.** The own corpus has one speaker (`spk01`), so own-corpus runs use
  `split_mode: single_speaker` (session-disjoint dev/eval, impostors from Common Voice). Results show
  within-speaker behaviour only; no population-level claim.
- **Replay CM models a fixed terminal.** It learns the enrolled microphone and room rather than
  replay in general, so it suits one enrolled microphone in one place and would reject more bona
  fide attempts from other devices. One room, one bona fide microphone, one eval playback device.
- **Live tests are acceptance tests.** Labels are set by the operator, attempts are few and the
  threshold is fixed; FAR/FRR/EER in the thesis come only from the offline runs.
- **The PIN bypasses the biometrics.** Whoever knows a login and its PIN gets in after three failed voice
  attempts, so FAR and APCER describe the voice path only. The PIN session is short and limited, which reduces
  the damage, not the bypass (`docs/SECURITY.md`, also what is left as further work).
- The GMM-UBM is trained on LibriSpeech (domain mismatch with VoxCeleb1). Common Voice digit strings
  are concatenated single words. The optional cross-domain CM (ASVspoof 2019 PA) is not done.
