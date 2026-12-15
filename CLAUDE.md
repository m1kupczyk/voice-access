# voice-access: engineering thesis

Voice-biometric access control system (Python 3.11, macOS Apple Silicon M1, CPU only).
Scope: speaker verification (ECAPA-TDNN via SpeechBrain vs MFCC+GMM-UBM), text-dependent
check (random digits + Whisper ASR), replay detection, FAR/FRR/EER evaluation, FastAPI + SQLite prototype.

**Read `PLAN.md` first.** It holds all design decisions, stages, completion criteria and the
progress checklist. Tick checklist items there when a task is done. `RECORDING_PROTOCOL.md`
covers own-corpus recording and consent.

## Stan projektu
- Stages 0-4 done on public data (VoxCeleb1-O, LibriSpeech UBM, Common Voice SW).
- Stage 6 (FastAPI + SQLite) done, including the live microphone test (`results/live/test1/`).
- Stage 5 (replay detection) done on the own corpus (`spk01`, 2 sessions, 12 replay sets):
  CM results in `results/replay/own_spk01_*_seed1234/` (primary + confound controls; PLAN quotes
  the confound-controlled `own_spk01_ctrl_hp_speech_aligned_seed1234`), system-level rates in
  `results/system/own_spk01_cm_*_seed1234/`. `api.replay.enabled` is true with the deployable CM
  (high-pass + no c0, `results/replay/own_spk01_ctrl_hp_noc0_seed1234`); live test 2 with this CM
  done (`results/live/test2/`).
  Optional cross-domain CM (ASVspoof 2019 PA) not done.
- Own-corpus runs done for stages 3-5 (`spk01` only, `split_mode: single_speaker`); more speakers
  would enable speaker-disjoint splits.
- Thesis tables (T1-T6) are generated, never typed: `python -m src.eval.thesis_tables --out results/thesis/<run_id>/`
  (reads stored results only; config `thesis_tables.*`; current run `results/thesis/tables_v5/`: md, tex, docx, json (schema 2: raw values, directions, sections, highlights `thesis_tables.highlights`); the admin page "Wyniki ewaluacji" shows its `tables.json`).
- README done.
- Pending: thesis text.

## Communication
- Talk to me in Polish. Code, docstrings, comments and commit messages in English.
- Be concise. Code over explanations.

## Code rules
- Change only what I ask. Never rewrite whole files.
- Layout: `src/{data,features,models,verification,antispoof,challenge,eval,api}`, `tests/`, `data/`, `results/`, `notebooks/`, `frontend/` (React + Vite + TS SPA; `npm run typecheck|lint|test|build`, built `frontend/dist` served by the API).
- Type hints, English docstrings and comments.
- All config in `config.yaml`, no magic numbers.
- Experiments must be reproducible: seed, results in `results/<experiment>/<run_id>/`
  (`metrics.json`, `scores.csv`, config copy, git hash) via `src/repro.py`.
- Never invent results or metrics. Every number must come from executed code and be saved in `results/`.
  No metric values in `PLAN.md` except ones quoted from `results/` with their path.
- Biometric data: store embeddings only, never commit raw audio. `data/`, `*.wav`, `*.db`,
  `pretrained_models/` stay gitignored. Common Voice data is never re-shared.

## Environment and commands
- Always run commands yourself in the project root with `.venv` activated (`source .venv/bin/activate`); do not ask me to run them.
- PyTorch and Whisper on CPU (device from `config.yaml`). No manual env exports; threads come from `runtime.num_threads`.
- Tests: `pytest -q`. Lint: `ruff check src tests`.
- API: `python -m src.api.main` → http://127.0.0.1:8000/
- SV experiments: `python -m src.eval.run_sv --system {gmm,ecapa}`; report: `python -m src.eval.report`.
- Challenge experiments: `python -m src.eval.run_challenge`.
- Live attempt stats: `python -m src.eval.live_stats --out results/live/<run_id>/` (`stats.json`, `attempts.csv`).

## Workflow
- After finishing a task: run pytest, show `git status`, commit with a short message
  (never commit `data/`, audio or temporary runs). No `Co-Authored-By` or any tool attribution in commits.
- Commands expected to take under ~10 minutes: run them yourself, redirect output to a log in `/tmp`,
  show only the last lines and key metrics.
- Longer jobs (full ECAPA runs, overnight loops): do not run them. Give me one exact command to paste
  into my terminal, then tell me what to ask you afterwards.
- Delete temporary run directories (smoke/debug tests) after checking them.
