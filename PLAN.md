# Voice-biometric access control: implementation plan

Engineering thesis. Python 3.11, macOS Apple Silicon (M1), CPU only.

This plan contains no metric values. Every number reported in the thesis must come from executed code and be stored under `results/`.

## 1. Decisions

- **Speaker verification data:** VoxCeleb1 test set scored with the official cleaned VoxCeleb1-O trial list. The pretrained SpeechBrain ECAPA-TDNN model was trained on VoxCeleb1 dev and VoxCeleb2, so VoxCeleb1 test is a fair, speaker-disjoint evaluation set.
- **UBM training data:** the GMM-UBM needs non-target background speech. The source is set by `gmm.ubm_source` in `config.yaml`.
  - Preferred: a subset of VoxCeleb1 dev. It is in-domain, which keeps the comparison with ECAPA fair.
  - Fallback: LibriSpeech train-clean-100. If used, the domain mismatch must be stated in the thesis.
  - **Current choice: LIBRISPEECH FALLBACK** (`gmm.ubm_source: librispeech_train_clean_100`, `data/librispeech/LibriSpeech/train-clean-100`). Read, close-talk English audiobook speech vs. noisy, multi-channel, in-the-wild VoxCeleb1 test speech: a **domain mismatch** that disadvantages the GMM-UBM baseline relative to ECAPA. State this in the thesis.
- **Own corpus:** Polish speakers, at least 2 sessions (first corpus: different days; series `multi1`: the same day allowed with a break of at least 3 h, section 9). Each session contains free speech (enrollment) and random digit strings (text-dependent tests). Every speaker signs a consent form. Speaker IDs are pseudonymized.
  - Current state: one speaker (`spk01`, several sessions). More speakers may be added later.
  - All own-corpus code works for any number of speakers. With at least `own_corpus.min_speakers_disjoint` speakers (3, planned config key), splits are speaker-disjoint. Below that, the **single-speaker setup** applies: dev/eval split by session, and impostor trials come from public-data speakers. The chosen mode is written to `metrics.json` (`split_mode: speaker_disjoint | single_speaker`, plus the speaker count).
- **Staging:** own recordings come later. Every stage is completable now with code, unit tests and public data. The own-corpus run is a separate final step of each stage that uses it.
- **Multi-speaker digit data (stage 4):** Mozilla Common Voice Single Word Target Segment, Polish, digits 0-9 only, stored in `data/raw/common_voice_sw/` (manual download, gitignored). License CC0, but the dataset terms forbid attempting to identify speakers and re-sharing the data; only derived metrics and embeddings stay in the project, never clips or speaker IDs mapped to anything else.
- **Replay corpus (stage 5):** bona fide = live own recordings; replay = the same recordings played back through several devices (phone, laptop, Bluetooth speaker) at several distances and re-recorded with the system microphone. Device and distance are stored in the manifest.
  - Optional cross-domain variant: train the countermeasure on ASVspoof 2019 PA and test it on the own recordings.
- **ASR:** `openai-whisper`, model `small`, on CPU, language `pl`. Model name and language are set in `config.yaml`.
- **Threshold policy:** thresholds are always selected on a dev split and reported on a separate eval split. Dev and eval never share speakers, except in the own-corpus single-speaker setup, where they are session-disjoint and the mode is recorded in `metrics.json`.
- **Reproducibility:** every experiment run writes `results/<experiment>/<run_id>/` with `metrics.json`, `scores.csv`, a copy of the config used, the seed and the git commit hash.
- **Biometric data:** raw audio is never committed. The API stores embeddings only and processes uploaded audio in memory.
- **Layout additions (approved):** `src/data/` and `results/` are not part of the layout in the project rules.

## 2. Directory structure

```
voice-access/
  PLAN.md
  config.yaml              # all parameters, paths, seeds, thresholds
  requirements.txt         # top-level dependencies, unpinned
  requirements.lock.txt    # pip freeze after first successful install
  .gitignore
  src/
    config.py              # load and validate config.yaml
    repro.py               # seeding, run directory, git hash, config snapshot
    data/
      audio.py             # load, resample to 16 kHz, mono, normalize, VAD trim
      voxceleb.py          # check download, build manifest, load trial list
      own.py               # own-corpus manifest, split mode (speaker-disjoint or single-speaker), device-disjoint splits
      record.py            # CLI recorder for own-corpus collection
      delete_person.py     # all local data of one person of a series: preview, deletion, report
      common_voice.py      # Common Voice SW manifest (pl digits), seeded synthetic digit strings
    features/
      mfcc.py              # MFCC + deltas + CMVN
      lfcc.py              # LFCC (and optional CQCC) for replay detection
    models/
      gmm_ubm.py           # UBM training, MAP adaptation, save/load
      ecapa.py             # SpeechBrain ECAPA wrapper, embedding cache
    verification/
      scoring.py           # GMM log-likelihood ratio, cosine similarity
      verifier.py          # common enroll/score interface for both systems
      enroll_quality.py    # enrollment recording: speech, level, clipping, noise, one voice
    antispoof/
      replay.py            # replay countermeasure: train, score, save/load
    challenge/
      digits.py            # random digit challenge generator
      asr.py               # Whisper wrapper
      normalize.py         # Polish/English number words -> digit string
      pipeline.py          # combined decision: CM + ASR + speaker verification
    eval/
      metrics.py           # FAR, FRR, EER, minDCF, threshold selection, bootstrap CI
      plots.py             # DET, ROC, score histograms
      run_sv.py            # stages 1-3 experiments
      run_challenge.py     # stage 4 experiments
      run_replay.py        # stage 5 experiments
      run_system.py        # full-system attack scenarios
    api/
      main.py              # FastAPI app and routes
      db.py                # SQLite schema and queries
      schemas.py           # pydantic request/response models
      service.py           # model loading and wiring
      security.py          # argon2id hashing, session tokens, PIN rules (auth extension)
      settings.py          # admin-editable policy settings (auth extension)
      auth.py              # login policy: voice login, PIN fallback, lockout, sessions
      admin_ops.py         # admin users / attempts / stats / settings / audit
      routes_auth.py       # /auth/* and /admin/* routes
      admin.py             # bootstrap CLI: create-admin
  tests/
  data/                    # gitignored
    raw/voxceleb1/
    raw/own/
    raw/common_voice_sw/   # Common Voice Single Word Target Segment (pl), never re-shared
    raw/asvspoof2019_pa/   # optional, stage 5 cross-domain variant
    manifests/
    embeddings/            # cached embeddings, regenerable
  results/                 # committed: metrics JSON/CSV, plots
  notebooks/               # analysis only, reads from results/
```

## 3. Dependencies

- **Core:** numpy, scipy, pandas, pyyaml, tqdm
- **Audio:** soundfile, librosa (I/O and features; torchaudio I/O is avoided because recent torchaudio versions removed it)
- **Machine learning:** torch, torchaudio (a version pair supported by SpeechBrain), speechbrain, scikit-learn (GMM, SVM)
- **ASR:** openai-whisper (requires system `ffmpeg`: `brew install ffmpeg`)
- **Evaluation:** matplotlib (DET curve with probit axes via `scipy.stats.norm.ppf`, ROC curve)
- **API:** fastapi, uvicorn, python-multipart, pydantic; SQLite via the standard library `sqlite3`; cryptography (AES-256-GCM of voice templates)
- **Measurement:** psutil (CPU, memory, swap)
- **Recording:** sounddevice
- **Development:** pytest, httpx (required by FastAPI `TestClient`), ruff
- **Version pinning:** `requirements.txt` lists top-level packages without versions. After the first successful install, `pip freeze > requirements.lock.txt` records exact versions. No versions are guessed in advance.

## 4. Verify pipeline

```mermaid
flowchart LR
  Challenge["GET /challenge: random digits + nonce"] --> Audio[Audio upload]
  Audio --> Loader["Load 16 kHz mono + VAD"]
  Loader --> CM["Replay CM score"]
  Loader --> ASR["Whisper small -> digits"]
  Loader --> SV["ECAPA embedding -> cosine"]
  CM --> Decision{"CM ok AND digits match AND score above threshold"}
  ASR --> Decision
  SV --> Decision
  Decision --> Log["SQLite attempt log, no audio"]
```

## 5. Stages and completion criteria

### Stage 0: Project setup

Work:
- Directory structure, `requirements.txt`, `config.yaml`, `.gitignore` (covers `*.wav`, `*.flac`, `*.m4a`, `data/`, `*.db`, `pretrained_models/`, `.venv`).
- Audio loader: load, resample to the configured sample rate, mono, amplitude normalization, energy-based VAD trimming.
- VoxCeleb1 test manifest and trial list loader; integrity check against the official trial list.
- Own-corpus recorder CLI and written recording protocol (sessions, prompts, devices, consent).
- `src/config.py` and `src/repro.py` (seed, run directory, config snapshot, git hash).

Done when:
- `pip install -r requirements.txt` succeeds in `.venv` on M1 and `requirements.lock.txt` is generated.
- Loader unit tests pass (resampling, mono conversion, VAD trimming).
- The VoxCeleb1 check finds every file referenced by the official trial list.
- `git status` shows no audio files.

### Stage 1: MFCC + GMM-UBM baseline

Work:
- MFCC with deltas and CMVN (cepstral mean and variance normalization); parameters in `config.yaml`.
- UBM training on the configured background data, MAP adaptation of means per enrolled speaker.
- Log-likelihood-ratio scoring of all VoxCeleb1-O trials.

Done when:
- A seeded run saves the UBM, `scores.csv` and `metrics.json` (EER) under `results/gmm/<run_id>/`.
- Identical results for the same seed and one thread; spread across seeds reported as mean ± std.
- Training and scoring time on M1 CPU is recorded in `metrics.json`.

### Stage 2: ECAPA embeddings + cosine scoring

Work:
- SpeechBrain `speechbrain/spkrec-ecapa-voxceleb` on CPU (device from `config.yaml`).
- Embedding extraction with caching in `data/embeddings/`.
- Cosine scoring on the same trial list as stage 1.

Done when:
- `scores.csv` and `metrics.json` (EER) are saved under `results/ecapa/<run_id>/`.
- The measured EER is compared with the value reported on the model card (looked up from the source, not quoted from memory) and any gap is explained.
- Model card reference: EER 0.80% on the cleaned VoxCeleb1 test set (release 05-03-21). Source: https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb (fetched 2026-11-19). The card does not state which trial list, scoring or normalization was used; compare with that caveat.

### Stage 3: Evaluation module

Work:
- FAR, FRR, EER, minDCF (cost parameters in `config.yaml`).
- DET and ROC curves, score histograms.
- Threshold selection: EER point or a FAR target from config, selected on dev, applied on eval (speaker-disjoint split, seeded).
- Speaker-level bootstrap confidence intervals.

Done when:
- Unit tests on synthetic scores reproduce analytically known values (e.g. perfectly separated scores, identical distributions).
- EER agrees with an independent calculation based on `sklearn.metrics.roc_curve`.
- A joint DET/ROC figure comparing GMM-UBM and ECAPA is saved in `results/`.
- A threshold-transfer report (dev threshold, eval FAR/FRR) is saved as JSON/CSV.

Note: VoxCeleb1-O has no dev split, so dev-to-eval threshold transfer (`speaker_disjoint_split`, `transfer_threshold` in `src/eval/metrics.py`) is implemented and tested on synthetic data only. The first real threshold-transfer report is produced in stage 4 on Common Voice SW speakers (speaker-disjoint dev/eval split, seeded). The own-corpus run is the final step: speaker-disjoint with at least 3 speakers, otherwise single-speaker (session-disjoint), with the mode in `metrics.json`.

### Stage 4: Text-dependent verification (random digits + ASR)

Work:
- Random digit challenge generator: `secrets` in the API, a seeded RNG in experiments; length in config.
- Whisper `small` transcription on CPU, language from config.
- Normalization of Polish (and English) number words and digit formats to a digit string.
- Combined decision: transcribed digits match the challenge AND speaker score is above the threshold.
- Multi-speaker evaluation data: Common Voice SW, Polish digits 0-9 (`data/raw/common_voice_sw/`). Inspection of `validated.tsv` (executed code): 821 validated digit clips from 109 speakers; 56 speakers have all 10 digits, 62 have at least 9; every speaker has exactly **one take per digit** (no speaker has two takes of any digit). Clips of one speaker can therefore not be reused as separate enrollment and test material per digit. Scheme: per speaker, a seeded split of the available digits into **5 enrollment digits** (clips concatenated into one enrollment utterance, one embedding) and the remaining digits as the **test pool**; test strings (length 4, distinct digits, 5 per speaker) are built only from the test pool, with seeded random silences between clips. Enrollment and test clips are disjoint. Speakers with fewer than 9 digits are excluded (count logged). Enrollment and test digit sets differ per speaker, so enrollment is text-independent with respect to the test strings.
- Attack scenarios on Common Voice data: `impostor` (another speaker saying the challenge digits), `wrong_digits` (owner, random different challenge), `replay` (owner's utterance played for a different challenge, taken from another utterance of the same owner). `wrong_digits` and `replay` differ only in how the challenge is drawn; both test the digit check on genuine voice.
- Enrollment is ~5 clips (about 3-5 s) and tests ~4 clips, so ECAPA EER here is for very short utterances and has few trials per speaker; confidence intervals (speaker bootstrap) are reported.
- Speaker-disjoint dev/eval split of Common Voice speakers for threshold selection and transfer.
- Own corpus (final step): `spk01` digit recordings as a real-conditions test and for the demo.

Done when (now, public data):
- Results JSON is saved on Common Voice SW synthetic strings with ASR digit-string accuracy, digit error rate, CPU latency and ECAPA EER on short digit utterances.
- Results are saved for three attacks: zero-effort impostor saying the correct digits (another speaker's string), genuine speaker saying wrong digits, and a pre-recorded genuine utterance with different digits.
- The threshold-transfer report (dev threshold, eval FAR/FRR) is saved.
- Unit tests for number-word normalization and synthetic string construction (seeded, deterministic) pass.

Done when (final step, own corpus):
- The same metrics are saved for `spk01` recordings, with `split_mode` and speaker count in `metrics.json`.

Limitation (state in the thesis): concatenated single-word clips lack coarticulation and natural prosody, silences are artificial, and a speaker's clips usually come from one session and device. ASR and ECAPA results on synthetic strings are therefore not equivalent to naturally read digit strings; the `spk01` run is the real-conditions check.

### Stage 5: Replay detection

Work:
- LFCC features (CQCC if time allows).
- Two classifiers: GMM pair (bona fide vs replay, log-likelihood ratio) and SVM on utterance-level statistics.
- Split logic: unseen-device split always; speaker-disjoint split only with at least 3 speakers; split mode recorded in `metrics.json`.
- Integrate the countermeasure into `challenge/pipeline.py`.
- Own corpus (final step): bona fide = live own recordings; replay = those recordings played through several devices at several distances and re-recorded (device and distance in the manifest).
- Optional cross-domain variant: train on ASVspoof 2019 PA, test on the own recordings.
- Confound controls on the own corpus (each its own run id, `--set` overrides of `antispoof.replay` keys whose defaults keep the primary behaviour): 120 Hz high-pass (`highpass_hz`); speech only (`align_crop: speech`: replays cut to their source clip's VAD span located by cross-correlation, checked against an energy-envelope lag; bona fide cut to their own span); non-speech only (`align_crop: nonspeech`: only audio outside that span); trivial `shortcut` baseline (logistic regression on duration and energy statistics); level control (`features.lfcc.drop_c0`: c0 and its deltas removed, since LFCC has no CMVN), with per-class speech level, noise floor and SNR of the LFCC input in `metrics.json` (`lfcc_input_level_db`, `antispoof.replay.level_stats`). Source alignment needs the source clip, so `align_crop` models are offline controls and cannot score raw audio; the deployable confound control is the high-pass (no alignment).
- Secondary result: rotation over every (dev session, dev device set) assignment (`antispoof.replay.rotation`); the configured split stays primary. CM for the system-level run: among `antispoof.replay.detectors`, lowest dev out-of-fold EER, ties -> config order (the rule uses dev scores only, but it was fixed after an exploratory look at eval results; state this in the thesis).

Done when (now):
- LFCC, both classifiers, split logic and pipeline integration pass unit tests on synthetic data.

Done when (final step, own corpus):
- Countermeasure EERs are saved for the unseen-device split, and for the speaker-disjoint split if at least 3 speakers exist.
- The countermeasure threshold is selected on dev and reported on eval.
- System-level acceptance rates are reported separately for genuine users, zero-effort impostors and replay attacks.
- Optional: cross-domain EER (ASVspoof 2019 PA train, own recordings test) is saved.

### Stage 6: FastAPI + SQLite (enroll/verify)

Work:
- Endpoints: `POST /enroll`, `GET /challenge` (nonce with expiry, one-time use), `POST /verify`, `DELETE /users/{id}`.
- Tables: `users`, `embeddings` (model name, vector as BLOB, timestamp), `challenges`, `attempts` (scores and decision, no audio).
- Thresholds and model choice loaded from `config.yaml`.

Done when:
- `TestClient` tests pass for the full enroll -> challenge -> verify flow, expired challenges and reused challenges.
- A test confirms that no audio is written to disk.
- A manual end-to-end test with a microphone succeeds (final step, `spk01` demo).

## 6. Progress checklist

### Stage 0: Project setup
- [x] Directory structure created
- [x] `requirements.txt` written, installed in `.venv`, `requirements.lock.txt` generated
- [x] `config.yaml` with all parameters, paths and seeds
- [x] `.gitignore` excludes audio, `data/`, databases, pretrained models, `.venv`
- [x] `src/config.py` and `src/repro.py`
- [x] Audio loader + unit tests
- [x] VoxCeleb1 test downloaded, manifest built, trial list check passes
- [x] Own-corpus recorder CLI + recording protocol + consent form (CLI `python -m src.data.record`, `RECORDING_PROTOCOL.md`, template `docs/consent_form.md`; signed forms are kept offline, never in the repository)
- [x] Own-corpus split mode (speaker-disjoint with >= 3 speakers, else single-speaker) + unit tests, mode written to `metrics.json`
- [x] Final step: `spk01` session 1 recorded (2026-12-10, `data/raw/own/spk01/s1/`)
- [x] Final step: `spk01` session 2 recorded (2026-12-11, `data/raw/own/spk01/s2/`)

### Stage 1: MFCC + GMM-UBM
- [x] MFCC + deltas + CMVN (`src/features/mfcc.py`)
- [x] UBM background data prepared: **LibriSpeech train-clean-100 fallback** (domain mismatch, see section 1)
- [x] UBM training + MAP adaptation
- [x] LLR scoring on VoxCeleb1-O, results saved (`python -m src.eval.run_sv --system gmm`)
- [x] Reproducibility check (identical results for the same seed and one thread; spread across seeds reported as mean ± std)

### Stage 2: ECAPA + cosine
- [x] ECAPA wrapper on CPU with embedding cache (`src/models/ecapa.py`)
- [x] Cosine scoring on VoxCeleb1-O, results saved (`results/ecapa/full_seed1234/`)
- [x] Comparison with the model card value (see below)

Stage 2 result (`results/ecapa/full_seed1234/metrics.json`, 37611 trials, seed 1234, 1 thread, CPU): measured EER 0.899% vs. model card 0.80%, an absolute gap of about 0.10 pp (about 12% relative). The gap was not diagnosed by experiment. Possible, untested causes: unknown trial list/scoring protocol of the card; our audio pipeline (peak normalization, no VAD) vs. the SpeechBrain recipe; checkpoint revision differences; no score normalization; single-utterance enrollment. Testing any of these requires a separate ablation run.

### Stage 3: Evaluation
- [x] FAR, FRR, EER, minDCF + unit tests on synthetic scores
- [x] Cross-check against `sklearn.metrics.roc_curve`
- [x] DET/ROC plots (GMM vs ECAPA) (`python -m src.eval.report`, output in `results/eval/sv_report/`)
- [x] Threshold selection on dev, transfer to eval (first real report: `results/challenge/cv_full_seed1234/metrics.json`, Common Voice SW)
- [x] Final step: threshold transfer on the own corpus (split mode in `metrics.json`) (`results/challenge/own_spk01_seed1234/metrics.json`: `split_mode: single_speaker`, `n_speakers: 1`, threshold 0.467 from `results/challenge/cv_full_seed1234/metrics.json`)
- [x] Bootstrap confidence intervals (speaker-level, enrollment speakers as clusters)

### Stage 4: Text-dependent
- [x] Digit challenge generator
- [x] Whisper small wrapper on CPU
- [x] Number-word normalization + unit tests
- [x] Combined decision
- [x] Common Voice SW (pl digits 0-9) downloaded to `data/raw/common_voice_sw/`, digit clip table built (`src/data/common_voice.py`, in memory, pseudonymized)
- [x] Seeded synthetic digit strings per speaker (disjoint enrollment/test clips) + unit tests
- [x] ASR accuracy, digit error rate and latency results (Common Voice SW) (`results/challenge/cv_full_seed1234/`)
- [x] ECAPA EER on short digit utterances (Common Voice SW, speaker-disjoint dev/eval) (same run)
- [x] Attack scenario results (impostor, wrong digits, pre-recorded utterance) (Common Voice SW) (same run)
  - `results/challenge/cv_full_seed1234/metrics.json` predates the accept counts, exact CIs, `far_frr_dev`/`far_frr_eval` and `git_dirty` fields. Rerun with the same settings (seed 1234, `num_threads` 1) as `results/challenge/cv_full_ci_seed1234/` at `07da11a` (on `main`, `run_info.json`: `git_dirty: false`): `scores.csv` byte-identical, every shared `metrics.json` value identical except the four latency fields, threshold bit-identical, so `api.threshold_file` and the own-corpus run keep referencing `cv_full_seed1234`. Thesis tables T2a-T2c read the rerun (exact Clopper-Pearson CIs in `scenarios_*`, `far_frr_*`).
- [x] Final step: `spk01` real-conditions test (same metrics, split mode in `metrics.json`) (`results/challenge/own_spk01_seed1234/metrics.json`)
  - Enrollment: free speech of session 1; test: 30 digit strings of session 2; impostors: 20 Common Voice SW speakers (100 trials). Bona fide only, replay clips excluded.
  - From `results/challenge/own_spk01_seed1234/metrics.json` (rerun on a clean tree at `a7e4dc7`, `run_info.json`: `git_dirty: false`; scores and all non-latency metrics identical to the earlier run): digit-string accuracy 0.967, digit error rate 0.0056, ASR latency mean 2.02 s; ECAPA EER 0.0 (30 target / 100 non-target); combined acceptance genuine 0.967, impostor 0.0, wrong digits 0.0, replay 0.0.
  - Exact 95% Clopper-Pearson CIs (`scenarios.*_ci`, `far_frr`, same file), threshold 0.467: combined acceptance genuine 29/30 [0.828, 0.999], impostor 0/100 [0, 0.036], wrong digits 0/30 [0, 0.116], replay 0/30 [0, 0.116]; speaker-only FAR 0/100 [0, 0.036], FRR 0/30 [0, 0.116]; combined FAR 0/100 [0, 0.036], FRR 1/30 [0.001, 0.172].
  - The single digit error (`s2/digits_06`, `113041` -> `13041`) is Whisper dropping one of two repeated adjacent digits; the label is correct (confirmed by the speaker).
  - Too few trials for meaningful CIs: one speaker, so the speaker-level bootstrap has a single cluster and `eer_ci` [0, 0] is degenerate; FAR/FRR at the transferred threshold now carry exact binomial CIs (above), which are wide. Within-speaker, cross-domain impostors only; no population-level claim.

### Stage 5: Replay detection
- [x] LFCC features (CQCC optional) (`src/features/lfcc.py`, `features.lfcc`; CQCC not implemented)
- [x] GMM countermeasure (`src/antispoof/replay.py`, GMM pair, score = mean frame LLR)
- [x] SVM countermeasure (`src/antispoof/replay.py`, LFCC mean + std per utterance)
- [x] Split logic (unseen-device always, speaker-disjoint only with >= 3 speakers) + unit tests (`src/data/own.py`, `tests/test_replay.py`; source clip and its replays always in one fold)
- [x] Countermeasure integrated into pipeline (`decide`/`ChallengePipeline` in `src/challenge/pipeline.py`, API `load_replay_detector`; runs: `python -m src.eval.run_replay`, `python -m src.eval.run_system`)
- [x] Replay re-recording CLI (`python -m src.data.record_replay`, `tests/test_record_replay.py`; protocol in `RECORDING_PROTOCOL.md`)
- [x] Final step: replay corpus recorded (live own recordings replayed through several devices, device/distance metadata) (12 sets: sessions 1-2 x `bt_speaker`/`phone`/`tablet` x 20/100 cm, `data/raw/own/recordings.csv`)
- [x] Final step: CM EER on unseen-device split (+ speaker-disjoint split if >= 3 speakers) (`split_mode: single_speaker`, `n_speakers: 1`: speaker-disjoint split skipped; all runs seed 1234, `git_dirty: false`)
  - Configured split (same in every run below): dev = session 1, playback devices `bt_speaker` + `phone`; eval = session 2, device `tablet`; 186 replays dropped (device fold differs from source-session fold). Dev 31 bona fide (30 digits + 1 free) and 124 replays (62 per device, 62 per distance); eval 31 bona fide (30 + 1) and 62 replays (31 at 20 cm, 31 at 100 cm). Threshold: EER point of dev out-of-fold scores. ISO/IEC 30107-3 terms, exact 95% Clopper-Pearson CIs.
  - Preprocessing review: VAD runs once, in the CM (`antispoof.replay.vad`); the loader skips it (`ecapa.vad: false`) in `run_replay`, `run_system` and the API alike. No bug; regression test `test_cm_preprocessing_matches_api`.
  - **Quoted, confound-controlled variant** (`results/replay/own_spk01_ctrl_hp_speech_aligned_seed1234/metrics.json`: 120 Hz high-pass + speech-only source-aligned cut; offline only): GMM eval EER 0.0, APCER 0/62 [0, 0.058], BPCER 5/31 [0.055, 0.337]; SVM eval EER 0.0, APCER 0/62 [0, 0.058], BPCER 0/31 [0, 0.112]. Rotation (6 assignments, `rotation.csv`), eval EER mean [min, max]: GMM 0.0054 [0, 0.0323], SVM 0.0040 [0, 0.0242].
  - Primary, config as is, deployable (`results/replay/own_spk01_primary_seed1234/metrics.json`): GMM eval EER 0.0, APCER 0/62 [0, 0.058], BPCER 4/31 [0.036, 0.298]; SVM eval EER 0.0, APCER 0/62 [0, 0.058], BPCER 0/31 [0, 0.112]. Rotation eval EER: GMM 0.0108 [0, 0.0645], SVM 0.0054 [0, 0.0323].
  - Controls (`results/replay/own_spk01_ctrl_*_seed1234/metrics.json`, eval EER on the configured split, rotation mean in brackets): `shortcut` on untrimmed clips 0.0 (0.0417); non-speech only: GMM 0.0 (0.0134), SVM 0.0645 (0.0733); high-pass only: GMM 0.0, SVM 0.0; speech only: GMM 0.0, SVM 0.0; `shortcut` on high-pass + speech-only cuts 0.0968 (0.1680). The configured VAD leaves the artifacts in: LFCC input mean 4.19 s for bona fide digits vs 8.05 s for replayed digits (primary `lfcc_input_seconds`), 4.19 s vs 4.12 s after the aligned cut (quoted variant). Alignment: waveform vs envelope lag disagreement at most 0.046 s over 372 replays; 3 free-speech replays miss part of the source span (`alignment.clamped_s`, at most 1.787 s; s1 `bt_speaker` 20 cm, s2 `tablet` 20 and 100 cm).
  - Level control, c0 and its deltas dropped (`features.lfcc.drop_c0: true`), eval EER on the configured split, APCER/BPCER at the dev threshold, rotation eval EER mean [min, max]:
    - High-pass + no c0, deployable (`results/replay/own_spk01_ctrl_hp_noc0_seed1234/metrics.json`): GMM EER 0.0, APCER 0/62 [0, 0.058], BPCER 0/31 [0, 0.112], rotation 0.0054 [0, 0.0323]; SVM EER 0.0, APCER 1/62 [0.0004, 0.087], BPCER 0/31 [0, 0.112], rotation 0.0269 [0, 0.0968]. Selected on dev: GMM.
    - High-pass + speech-only aligned cut + no c0, offline (`results/replay/own_spk01_ctrl_hp_speech_aligned_noc0_seed1234/metrics.json`): GMM EER 0.0, APCER 0/62 [0, 0.058], BPCER 0/31 [0, 0.112], rotation 0.0 [0, 0]; SVM EER 0.0, APCER 2/62 [0.004, 0.112], BPCER 0/31 [0, 0.112], rotation 0.0108 [0, 0.0645]. Selected on dev: GMM.
    - Same rows with c0 (`results/replay/own_spk01_ctrl_highpass_seed1234/metrics.json`): GMM BPCER 4/31 [0.036, 0.298], rotation 0.0121 [0, 0.0726]; SVM BPCER 0/31, rotation 0.0054 [0, 0.0323]; EER 0.0 and APCER 0/62 for both.
    - LFCC input level over all clips (`lfcc_input_level_db`, dB re full scale after peak normalization, noise floor = 10th percentile of frame energies): high-pass input, bona fide digits speech -18.0 dB, SNR 32.8 dB [18.0, 48.2]; replayed digits speech -18.9 dB, SNR 25.5 dB [13.4, 44.6] (`ctrl_hp_noc0`); after the aligned cut, replayed digits speech -17.7 dB, SNR 23.8 dB [10.6, 44.4] (`ctrl_hp_speech_aligned_noc0`). Replays have a higher noise floor and lower SNR on average, but the ranges overlap and speech levels match.
    - Reading: removing c0 does not reduce separation (EER stays 0.0; GMM BPCER drops to 0/31), so absolute level is not what the detector uses. SNR/floor shape is not fully removed by dropping c0 (pause spectra remain in c1..c19), so this excludes the level shortcut, not every channel-noise cue.
  - Reading: recording artifacts alone (duration, silences, clicks, rumble) separate the classes, and the background alone is as discriminative as the full clip, so the primary EER does not show that the detector uses the replay channel on speech. The speech-only variant keeps EER 0.0, so in this corpus the channel on speech is also separable. GMM BPCER includes the single free-speech eval clip (rejected by GMM in every run except non-speech only). One speaker, one room, one bona fide microphone, one eval device, 31 + 62 eval clips: APCER upper CI 0.058, BPCER intervals wide; no population-level claim.
- [x] Final step: system-level rates (genuine, impostor, replay) (`results/system/own_spk01_cm_primary_seed1234/metrics.json`, `results/system/own_spk01_cm_hp_speech_aligned_seed1234/metrics.json`, `results/system/own_spk01_cm_hp_noc0_seed1234/metrics.json`)
  - CM chosen on dev only: GMM in both (dev out-of-fold EER 0.0 for GMM and SVM, tie -> config order). Speaker threshold 0.467 (`results/challenge/cv_full_seed1234/metrics.json`), enrollment: free speech of session 1. Eval fold only: genuine = 30 session-2 digit clips, replay = 60 `tablet` replays of them (challenge = source digits, worst case), impostor = 20 Common Voice SW speakers (100 strings).
  - Primary CM, acceptance CM off -> on: genuine 29/30 [0.828, 0.999] -> 27/30 [0.735, 0.979]; impostor 0/100 [0, 0.036] -> 0/100 [0, 0.036]; replay 8/60 [0.059, 0.246] -> 0/60 [0, 0.060] (CM off: 7/30 at 20 cm, 1/30 at 100 cm).
  - Confound-controlled CM (offline, source-aligned cut): genuine 29/30 -> 26/30 [0.693, 0.962]; impostor 0/100 -> 0/100; replay 8/60 -> 0/60 [0, 0.060].
  - **Deployable CM** (high-pass + no c0, `results/system/own_spk01_cm_hp_noc0_seed1234/metrics.json`, used by the API): genuine 29/30 [0.828, 0.999] -> 29/30 [0.828, 0.999]; impostor 0/100 [0, 0.036] -> 0/100 [0, 0.036]; replay 8/60 [0.059, 0.246] -> 0/60 [0, 0.060]; by distance CM off -> on: 20 cm 7/30 [0.099, 0.423] -> 0/30 [0, 0.116], 100 cm 1/30 [0.001, 0.172] -> 0/30 [0, 0.116]. Without the CM, 7/30 replays at 20 cm pass speaker + digits checks. CM alone accepts 33/100 [0.239, 0.431] Common Voice bona fide strings (`scenarios.impostor.accept_cm_only`).
  - CM alone accepts only 38/100 (primary, `results/system/own_spk01_cm_primary_seed1234/metrics.json`) and 6/100 (controlled, `results/system/own_spk01_cm_hp_speech_aligned_seed1234/metrics.json`) Common Voice bona fide strings (`scenarios.impostor.accept_cm_only`): the CM models the enrolled microphone and room rather than replay in general, so it fits a fixed-terminal scenario (one enrolled microphone in one place) and would raise BPCER for users on other devices.
  - Deployment: the aligned-crop variant is offline-only (needs the source clip); the deployable confound-controlled CM is the high-pass + no c0 one without alignment (system-level rates above).
- [ ] Optional: cross-domain CM (ASVspoof 2019 PA train, own recordings test)

### Stage 6: API
- [x] SQLite schema and access layer (`src/api/db.py`)
- [x] `POST /enroll`
- [x] `GET /challenge`
- [x] `POST /verify`
- [x] `DELETE /users/{id}`
- [x] `TestClient` tests (flow, expiry, reuse, no audio on disk) (`tests/test_api.py`, mocked ASR/ECAPA)

- [x] Live attempt statistics: operator scenario label on `/verify` (`api.scenarios`, statistics only, never used in the decision), rejection reason per attempt (`speaker`, `digits`, `both`, `expired`, `replay_cm`), `GET /stats`, `GET /stats.csv`, "Statystyki" view, CLI `python -m src.eval.live_stats --out results/live/<run_id>/` (`stats.json`, `attempts.csv`)

Live statistics are an acceptance test of the running prototype, not a replacement for the offline evaluation: labels are set by the operator, attempts are few and not a controlled trial list, and the threshold is fixed. FAR/FRR/EER in the thesis come only from the offline runs (stages 1-5).

Run: `python -m src.api.main`, then http://127.0.0.1:8000/ (Polish UI, microphone via MediaRecorder). Audio is the raw request body (decoded in memory by libsndfile or ffmpeg pipes); multipart is not used because Starlette spools parts over 1 MB to a temporary file. Replay CM hook: `api.replay` in `config.yaml` (disabled until stage 5).
- [x] Final step: manual end-to-end microphone test (`spk01` demo) (`results/live/test1/`, 27 attempts, threshold 0.467)
  - genuine 11/11 accepted; wrong digits 5/5 rejected (reason `digits`); impostor 6/6 rejected (5 `speaker`, 1 `both`); phone replay 5/5 rejected (4 `speaker`, 1 `both`), replay max speaker score 0.410.
  - Replay was rejected only by channel degradation (phone playback lowered the ECAPA score below the threshold), not by a countermeasure: `api.replay.enabled: false`, no CM score was computed. This is no replay defence; a higher-quality playback chain may pass. Stage 5 must provide the countermeasure.
- [x] Live test 2 with the deployable CM enabled (`api.replay.enabled: true`, `results/replay/own_spk01_ctrl_hp_noc0_seed1234`; protocol in `RECORDING_PROTOCOL.md`, results in `results/live/test2/`). Record with the results: browser name and version (same browser for enrollment and all attempts), replay B attempt range, `api.audio_bits_per_second`.
  - Operator-labelled acceptance test, one speaker (`spk01`), 52 attempts, speaker threshold 0.467, CM `gmm` (`unseen_device` split) with threshold 1.991 (`replay_cm.threshold_used` in `results/live/test2/stats.json`). Not a replacement for the offline evaluation (stages 1-5). Browser: Chrome 159.0.8154.59 (arm64) for enrollment and all attempts; `api.audio_bits_per_second: 128000`.
  - Blocks from the operator log (`--block`, attempt ids): genuine 1-21, wrong_digits 22-26, replay A 27-31 (old corpus digit clips played from the phone at 20 cm), replay B 32-52 (challenge read into the phone voice recorder, played from 20 cm within the challenge TTL). Rates: exact 95% Clopper-Pearson CI.
  - Genuine (`results/live/test2/stats.json`): accepted 20/21 (CI 0.762-0.999), CM accepted 21/21 (CI 0.839-1.000), lowest genuine CM score 3.152 (`attempts.csv`). The one rejection is #2 (`digits`: expected 7819, recognized 7879). The operator thinks they misread a digit, but replay B #52 with the same string 7819 was also recognized as 7879, so a Whisper error is possible; #2 is kept as a genuine rejection.
  - Wrong digits: accepted 0/5 (4 `digits`, 1 `both`), CM accepted 5/5.
  - Replay A: accepted 0/5, CM accepted 0/5, would pass without CM 0/5 (all `replay_cm`; the replayed clips do not contain the challenge digits).
  - Replay B, one invalid attempt excluded (operator mis-click, nothing played; #33 or #41, operator unsure; both have non-digit ASR output and a CM rejection, and both exclusions give the same counts: `results/live/test2/excl41/stats.json`, `results/live/test2/excl33/stats.json`): n=20, accepted 1/20 (CI 0.001-0.249), would pass without CM (digits and speaker OK) 9/20 (CI 0.231-0.685), CM accepted 2/20 (CI 0.012-0.317).
  - Replay B, all 21 attempts (`results/live/test2/stats.json`): accepted 1/21 (CI 0.001-0.238), would pass without CM 9/21 (CI 0.218-0.660), CM accepted 2/21 (CI 0.012-0.304).
  - The accepted replay B attempt is #40: CM score 2.440 vs threshold 1.991, speaker score 0.544 vs 0.467. The other CM pass, #46 (CM 2.024), was rejected on `speaker` (0.333). Replay B CM scores sit much closer to the threshold than replay A, so the strong attack is not reliably separated by this CM; the CM blocked 8 of the 9 B attempts that digits and speaker would have accepted.

### Thesis
- [x] Thesis tables generated from stored results, no hand-typed numbers (`python -m src.eval.thesis_tables --out results/thesis/<run_id>/`; T1-T6 in `results/thesis/tables_v2/tables.md`, `tables.tex` and `tables.docx` (Word: Polish captions with SEQ fields, decimal comma, `thesis_tables.language`), each with its source paths and CI method; `tables_v1` kept, superseded: T2b-T2c without CIs). Current run `results/thesis/tables_v5/` (git `5d438d5`, clean tree; md, tex and docx identical to `tables_v4`, only `highlights` in `tables.json` changed: live test 2 replay B card instead of T5 genuine with CM on); previous run `results/thesis/tables_v4/` (git `d4929f3`, clean tree): md and tex identical to `tables_v3`/`tables_v2`; docx differs from `tables_v3` only in Polish labels (scenario, decision, block, variant, detector and CI-method names, captions and notes without English identifiers; every number unchanged); `tables.json` schema 2 adds raw values per cell (k, n, rate, ci_lo, ci_hi, unit), direction, source file and key, T4 groups, sections, glossary and highlights (`thesis_tables.highlights`, cell references only)
- Figures are not copied: DET and ROC curves stay in `results/eval/sv_report/` (`det_gmm_vs_ecapa.pdf`/`.png`, `roc_gmm_vs_ecapa.pdf`/`.png`).

## 7. Risks and notes

- VoxCeleb requires registration and a manual download; VoxCeleb1 dev (for the UBM) is large.
- torch, torchaudio and SpeechBrain versions must be mutually compatible; record the working set in `requirements.lock.txt`.
- If the LibriSpeech UBM fallback is used, the GMM baseline suffers from domain mismatch; state this in the thesis.
- The own corpus is small, so confidence intervals will be wide; always report them.
- With a single own speaker, no speaker-disjoint split exists: own-corpus results show within-speaker (session-to-session) behaviour only, impostors come from public data, and no population-level claim can be made from them. The split mode is in every `metrics.json`; state it in the thesis.
- Common Voice SW synthetic digit strings are concatenations of isolated words (no coarticulation, artificial silences, usually one session and device per speaker), so ASR and short-utterance EER on them may differ from natural digit strings. Speakers with too few clips per digit are excluded, which reduces the speaker count.
- Common Voice terms forbid identifying speakers and re-sharing: no clips, transcripts or `client_id` mappings are committed; only aggregate metrics and regenerable embeddings are kept.
- Replay corpus with one speaker and few devices: the countermeasure may learn device- or room-specific cues; the unseen-device split is the main check. Own replay recordings carry artifacts absent from bona fide clips (longer clips with leading silence, Enter-key clicks, low-frequency rumble, truncated starts); a duration/energy baseline alone separates the classes, so stage 5 quotes the confound-controlled (source-aligned, speech-only, high-passed) variant next to the primary one. The optional ASVspoof 2019 PA variant measures cross-domain transfer (simulated vs real replay) and must be reported separately from in-domain results.
- Series `multi1`: with an assumed within-speaker error correlation of 0.1 one speaker is worth at most 10 independent trials, so the number of speakers, not of trials, limits what can be demonstrated (`docs/REQUIREMENTS.md`).
- PIN fallback bypasses the biometric checks: FAR and APCER describe the voice path only; state it with the results (`docs/SECURITY.md`).
- Losing the template key means enrolling everybody again; during `multi1` it would end the live test of every speaker without a finished session 2.
- Whisper at temperature 0 can repeat one phrase until its token limit; such an attempt takes several seconds longer (`results/slow_attempts/`). It is rejected by the digit check anyway and counts against WN-09.
- Biometric data falls under GDPR special categories: written consent, pseudonymized IDs, raw audio kept local only.
- Whisper `small` on CPU may be slow for interactive use; measure latency before choosing it for the API.
- No metric values belong in this document. Every number must come from executed code and be saved in `results/`.

## 8. Extensions: auth and admin

Policy layer on top of the stage 6 API (branch `feature/auth-ui`). **The per-attempt verification decision is unchanged**: thresholds, CM, features, ASR, ECAPA and `VoiceAccessService.verify` / `decide` are not modified; the login flow calls the same `verify` and only counts its outcomes. All results in `results/` stay valid: no experiment code or stored run changed, and the schema migration is additive only.

Design:
- **Roles.** Users log in with voice (PIN fallback); admins with login + password. Bootstrap: `python -m src.api.admin create-admin --name <name>` (password via `getpass`, never via arguments or logs). PINs and passwords are hashed with argon2id (`argon2-cffi`, parameters in `auth.password_hash`); plaintext is never stored, logged or echoed (request models use `SecretStr`, validation errors do not echo input).
- **Enrollment** is admin-only (enrollment station): `POST /admin/users` creates the user, embeds free speech with the existing enroll logic and stores the PIN chosen by the user. PIN rules: length from settings, `auth.pin` (repeated digit, ascending/descending run, list of rejected PINs). Changing the length rules does not invalidate existing PINs. The three `auth.pin` rules are on for new PINs (the refusal names the rule; the list of common PINs is short and chosen by hand); PINs set earlier keep working. The frontend shows and pre-checks only the rules `/health` reports as active (`pin_policy`, without the rejected list).
- **Login state machine** (server-side, `src/api/auth.py`): `POST /auth/voice/start {login}` issues a login challenge only if the account is `active` and enrolled. `POST /auth/voice/verify?nonce=` runs the existing verify; acceptance creates a session and resets the counters, rejection increments `voice_failures`; after `voice_max_attempts` the state is `pin_required`. `POST /auth/pin {login, pin}` is checked only in `pin_required`; after `pin_max_attempts` failures the account is `locked` for `lock_minutes` (0 = until admin unlock), after which it returns to `active` with counters reset (one lock cycle). Expired challenges, undecodable uploads, recordings without speech (400 `no speech in the recording`, no row in `attempts`, challenge used up), reused or non-login nonces are not counted. Errors are generic (unknown, locked and `pin_required` accounts give the same `/auth/voice/start` and `/auth/pin` responses); login responses never contain scores. A refusal from `/auth/voice/verify` (to the client that holds the login challenge) and a counted PIN failure carry only the generic reason, `next_step` (`voice`, `pin_required`, `locked`), `attempts_remaining` and, when locked, `locked_until` (null = until admin unlock; `pin_required` without a stored PIN is reported as `locked`). PIN refusals that are not counted (unknown login, account not in `pin_required`, already locked) stay a bare generic 401. `POST /auth/pin/change` needs a voice session (403 in a PIN session, nothing counted); a wrong current PIN counts as a PIN failure (response: attempts left). Also `POST /auth/logout`, `GET /auth/me`, `GET /auth/me/attempts` (own login history: time, method, granted/denied; no scores; paged like `/admin/attempts`).
- **Sessions.** Random token (`auth.session.token_bytes`), only its SHA-256 stored (`sessions`), HttpOnly cookie, SameSite=Strict, Secure from `auth.session.cookie_secure` (false on localhost), absolute TTL `session_ttl_minutes`; a session opened with a PIN lasts at most `auth.session.pin_ttl_minutes` and cannot change the PIN or send enrollment requests (`docs/SECURITY.md`). Locking an account or resetting its PIN revokes its sessions. **CSRF:** SameSite plus the required header `auth.csrf_header` on every state-changing auth/admin request (including the admin-only legacy `/enroll` and `DELETE /users`).
- **Settings** (`settings` table, `GET/PUT /admin/settings`): `voice_max_attempts`, `pin_max_attempts`, `lock_minutes`, `session_ttl_minutes`, `pin_length_min/max`; defaults and allowed ranges in `auth.settings`, validated server-side (integer, range, min <= max). Biometric thresholds, CM and models are shown read-only and cannot be set via the API. Every change is audited with old/new values.
- **Admin API** (admin session; 401 without one, 403 for a user session): `POST /admin/login`, `/admin/logout`, `GET /admin/me`, `GET/POST /admin/users`, `POST /admin/users/{id}/unlock`, `POST /admin/users/{id}/reset-pin`, `DELETE /admin/users/{id}` (response warns that attempts, PIN events and sessions are deleted by cascade), `GET /admin/attempts` (voice and PIN, filters, pagination), `GET /admin/stats` (acceptance per scenario, voice login success rate, PIN fallback rate, lockouts, CM rejections, score histograms with the thresholds; exact CIs; live operator data, not a replacement for the offline evaluation), `GET /admin/audit`. Admin logins have their own lockout (`auth.admin`).
- **Existing endpoints.** `/enroll`, `DELETE /users/{id}`, `/stats`, `/stats.csv` are admin-only (and audited); `/health` is public and also serves the client-side recording hint thresholds (`api.quality_hints`: too quiet, clipping, too short; advice only, never used in any decision), the scenario labels and the CSRF header name. `GET /challenge` and `POST /verify` (scores) are admin-only with the CSRF header: they are used only by the admin operator console ("Tryb testowy", scenario labels) for live tests; their decision logic is unchanged and `live_stats` reads their attempts as before (`source = operator`).
- **Schema** (`src/api/db.py`): new tables `admins`, `sessions`, `auth_events`, `settings`, `audit_log` (`CREATE TABLE IF NOT EXISTS`); new nullable or defaulted columns via `ALTER TABLE ADD COLUMN` if missing: `users.pin_hash/auth_state/voice_failures/pin_failures/locked_until`, `challenges.purpose`, `attempts.cm_threshold/git_commit/source` (`operator` for `/verify`, `login` for the login flow, NULL for attempts logged before). Existing columns are unchanged, so `src.eval.live_stats` reads the DB as before (`attempts.csv` keeps its columns; the stage before `multi1` appended the times of the stages and of the browser at the end). Checked on a temporary copy of `data/api/voice_access.db`: `live_stats` with the test 2 blocks reproduced every field of `results/live/test2/stats.json` except `generated_at`, `git_commit` and `db_path`, and a byte-identical `attempts.csv`; the real DB was not modified. Tests use a temporary schema copy only. The API (or `create-admin`) migrates the real DB on first start.

Frontend (`frontend/`):
- React + Vite + TypeScript (strict), Tailwind CSS, shadcn/ui components copied into the repo, lucide-react, Recharts, TanStack Query, React Router; no CDN or remote fonts. `package-lock.json` is committed; `node_modules/` and `dist/` are not. The API serves `api.frontend_dist` (default `frontend/dist`) with an SPA fallback to `index.html` after all API routes; unknown API paths stay JSON 404s and a missing build gives a page with the build commands. SPA paths (`/`, `/konto`, `/panel/...`) never collide with API paths. Dev: Vite proxy to 127.0.0.1:8000.
- One recorder component everywhere, with the stage 6 capture settings (constraints, bitrate from `/health`, MIME fallbacks), live level meter, waveform, timer and cancel. Quality hints (too quiet, clipping, too short) use `api.quality_hints` via `/health` (enrollment "too short": `api.min_enroll_speech_seconds`, the server criterion) and never block or change a decision.
- User pages (Polish): login -> challenge digits with TTL countdown -> recording -> granted/denied with attempts left; automatic switch to the PIN pad at `next_step = pin_required`; lock screen with a countdown to `locked_until` or "skontaktuj się z administratorem" (null). `/auth/voice/start` stays generic, so a returning user whose account is already in `pin_required` is offered the PIN pad from the generic refusal. Dashboard: own history (`/auth/me/attempts`), PIN change, logout.
- Admin pages: overview (KPIs; attempts per day by outcome from `GET /admin/stats?days=&tz_offset_minutes=`, field `daily`, defaults `auth.stats_days_*`; speaker and CM score histograms with threshold lines), users (unlock, reset PIN, delete with cascade warning), enrollment wizard (`POST /admin/users`), attempts (filters, paging, client-side CSV of all matching rows), settings (server ranges; thresholds read-only with the reason), audit log, test mode (operator console on `/challenge` + `/verify`, scenario label, the three checks with scores; live tests run here).
- Panel review changes (the per-attempt decision and every stored result are unchanged):
  - The panel address and the `create-admin` command are only in the README: no panel link in the user footer, no CLI hint on the admin login page.
  - Polish number agreement everywhere via `Intl.PluralRules('pl')` (`frontend/src/lib/plural.ts`: 1 próba, 2 próby, 5 prób; "Pozostała 1 próba / Pozostały 2 próby / Pozostało 5 prób").
  - Admin views show the three checks of a voice attempt as separate badges Mówca / Cyfry / CM (from `score_ok`, `digits_ok`, `cm_ok`; CM without a score = disabled) instead of one rejection reason; expired attempts show "Wygasło".
  - Voice attempts logged before `attempts.source` existed (NULL) are labelled "Sprzed migracji" and can be filtered (`GET /admin/attempts?source=pre_migration` -> `source IS NULL`); the rows are not backfilled.
  - Attempts table: pinned first column, horizontal scrolling. Users without a PIN (legacy `/enroll`) get a warning badge and a "Ustaw PIN" action (same `reset-pin` endpoint); new users are created only with a valid PIN (`POST /admin/users`, 422 otherwise).
  - Rates below `auth.rate_min_n` attempts are shown as "k/n (za mało prób)" with the percent and CI still visible (display only).
  - Long paths are shortened in the middle with the full path as tooltip and a copy button. One fixed meaning -> colour map for the panel (`frontend/src/lib/colors.ts`: granted/passed = success, denied/failed = destructive, warnings = warning, scenarios fixed by name).
  - Daily chart source switch (`GET /admin/stats?daily_source=login|operator|all`, `auth.daily_sources`, first entry = default for the API and the panel, which takes it from the response): login = voice and PIN logins, operator = test-mode voice attempts, all = every voice attempt (pre-migration included) plus PIN logins. Audit values are shown as `key: value` pairs.
- Panel additions:
  - "Wyniki ewaluacji" (`/panel/wyniki`, read-only): `src.eval.thesis_tables` also writes `tables.json` (the same formatted cells, captions, sources, CI method and notes in English and in `thesis_tables.language`); the panel only displays the file named by `api.eval_tables_json` (`GET /admin/eval-tables`), with its sources under every table, and computes nothing. Current run `results/thesis/tables_v5/` (git `5d438d5`, clean tree; md, tex and docx identical to `tables_v4`, only `highlights` in `tables.json` changed: live test 2 replay B card instead of T5 genuine with CM on); previous run `results/thesis/tables_v4/` (`tables_v3/` and `tables_v2/` stay).
  - Redesign on `tables.json` schema 2: "Najważniejsze wyniki" cards from `thesis_tables.highlights` (value, k/n, CI bar, glossary definition, link to the table, source file and key); four question sections (T1 / T2-T3 / T4-T5 / T6) each with "Jak czytać" (definitions only, no findings); value cells show the stored rate, k/n and the CI as a bar on a fixed 0-100 % scale whose track runs from the worse to the better end (fixed good/bad colours in `frontend/src/lib/colors.ts`), plus an arrow and text label ("wyżej/niżej = lepiej"), neutral cells uncoloured; Recharts bars with CI whiskers from stored chart specs (T1, T2c, T3a, T5, T6) with a table view; T4 shows the primary group (deployed + quoted CM) with "Pokaż kontrole (N)"; "Źródła (N)" collapsed with distinguishable short paths (run directory visible), full path in the tooltip and a copy button; glossary in a side panel; PL/EN switch. Raw values only place marks; no shown number is computed and no cell text is parsed. Schema 1 files fall back to plain tables.
  - Test-mode series counter: scored operator attempts per scenario for the selected user since the series start (local midnight or "Nowa seria") against `auth.test_series.targets` (`GET /admin/test-series`; expired attempts do not count, as in `RECORDING_PROTOCOL.md`).
  - User account: "od ostatniego logowania było X nieudanych prób" (`GET /auth/me`: `failed_since_last_login`, `previous_login_at`; voice and PIN login failures between the previous and the current successful login; counts only).
  - Microphone level meter before recording on the voice login page (nothing recorded or sent) with the `/health` quality hints.
- Enrollment quality control (branch `feature/enroll-quality`; the verification decision and every stored result are unchanged):
  - Purpose: catch operator error at the enrollment station (a recording that is too short, mostly silence, started too late), not an attack vector; the enrollment path is admin-only, so an attacker cannot reach it.
  - Server-enforced minimum `api.min_enroll_speech_seconds`: seconds of speech by the existing energy VAD (`audio.vad`, the one the CM uses; speech frames only, pauses excluded, `src.data.audio.speech_seconds`) on the decoded upload, not the file length. Fewer -> 422 (`enrollment speech too short: x s < y s`, shown in Polish in the panel). Applies to `POST /enroll`, `POST /admin/users` and the two actions below; existing embeddings are not re-checked. The value stays below the offline own-corpus enrollment (one `kind=free` clip per speaker, `data/raw/own/recordings.csv`); the source is in the comment next to the key in `config.yaml`. Served via `/health` for the panel texts.
  - Users page: column "Próbki" (`n_embeddings` of the served model); "Dodaj próbkę" (`POST /admin/users/{id}/samples`: one more embedding, the template stays their mean, as before) and "Zarejestruj od nowa" (`POST /admin/users/{id}/reenroll`: deletes the user's embeddings of the served model and stores one new one in a single transaction; other models' embeddings are kept; confirmation step in the dialog). Both: admin session + CSRF header, the same speech minimum, audited (`add_sample`, `reenroll`: embedding count before/after, model, speech seconds).
  - Re-enrollment fixes only the speaker template (ECAPA). The CM is trained on the microphone and room of the own corpus, so moving the station to another microphone or room needs a retrained CM (stage 5 run on recordings from the new setup), not a re-enrollment.
  - Enrollment and re-enrollment only by the admin at the station, by design: the admin confirms the user's identity, the recording goes through the same audio path (microphone, browser capture, decoding) as verification, and a stolen PIN cannot be used to replace the voice template (a user session could otherwise enroll the attacker's voice). There is deliberately no self-service enrollment for users; users can only file the requests below, which an admin decides.
  - Limitation: the VAD threshold is relative to the loudest frame, so digital silence gives 0 s of speech, but a recording of steady room noise alone can count as speech; the minimum guards against short or truncated recordings, not against a recording without a voice.
  - Checked in the browser pane on a temporary copy of `data/api/voice_access.db` (SQLite backup API, read-only; temporary admin in the copy; copy deleted, real DB hash unchanged), real models, synthetic 220 Hz microphone: 6 s recording -> Polish 422 message in the dialog; 18 s -> "Próbki" 1 -> 2; "Zarejestruj od nowa" with the confirmation step -> 1; both actions in "Dziennik zmian"; no page overflow at 375 px. Not verified: a real microphone.
- Enrollment requests (branch `feature/enroll-requests`; the verification decision and every stored result are unchanged; only embeddings are stored, never recordings):
  - Table `enroll_requests` (additive: `CREATE TABLE IF NOT EXISTS`, nothing else changed): `user_id`, `kind` (`add_sample` | `reenroll`), `status` (`pending` | `approved` | `rejected` | `expired`), `embedding` (+ `model_name`, `dim`; `add_sample` only), `score`, `threshold`, `speech_seconds`, `session_method`, `created_at`, `expires_at`, `decided_at`, `decided_by`, `note`; added by `ALTER TABLE ADD COLUMN`: `cm_score`, `cm_threshold`, `reject_reason` (admin view only). At most one pending request per user (partial unique index, 409). A pending request expires after `auth.enroll_requests.expire_hours` (checked on every request read or write, audited as `enroll_request_expire`). The embedding is dropped when a request is decided or expires (approval copies it into `embeddings`); requests are deleted with the user (cascade, counted in the delete response).
  - User (`/konto`, "Wzorzec głosu"): "Dograj próbkę" (`POST /auth/me/enroll-requests/sample`) only in a session opened by voice (a PIN session gets 403 `voice session required`); the recording must have `api.min_enroll_speech_seconds` of VAD speech (422, as for enrollment, not counted) and pass the checks of a voice login except the digits (a free-speech sample has no challenge): ECAPA cosine against the current template >= the API threshold AND, when `api.replay.enabled`, CM score >= the CM threshold, decided by the same `decide()` and CM scoring code as `/verify` (`VoiceAccessService.check_sample`; the per-attempt decision of `/verify` is unchanged). A sample failing any check is stored as rejected at once (no embedding kept, the failed check in `reject_reason` for the admin); the user sees only "Próbka nie została przyjęta" with the attempts left, never which check failed or a score. A rejected sample is a failed voice attempt in the same lockout counter as voice login (`users.voice_failures`, event `sample_fail`, not `voice_fail`, so login statistics keep their meaning); at `voice_max_attempts` the account goes to `pin_required` as after failed logins and the user's sessions are revoked (the next login needs the PIN). An accepted sample does not reset the counter. At most `auth.enroll_requests.max_per_day` requests (both kinds) per user in any 24 h, else 429 (not counted as a failure). "Poproś o ponowną rejestrację" (`POST /auth/me/enroll-requests/reenroll`, voice session) carries no recording: the admin re-enrolls the user in person. The account page shows the status and the admin note; users never see scores.
  - Admin ("Wnioski", `/panel/wnioski`, pending count in the menu): list with date, kind, session method, score / threshold, speech seconds and decision. "Zatwierdź" (`add_sample`): the stored embedding is appended with the same code as `POST /admin/users/{id}/samples` (`VoiceAccessService.store_sample`; template = mean). "Odrzuć" (either kind) with an optional note; the template is unchanged. A re-enrollment request is approved only by the existing "Zarejestruj od nowa" (`POST /admin/users/{id}/reenroll`), which marks it approved; a pending sample request of that user is then rejected (`superseded by re-enrollment`), because it was checked against the replaced template. Admin session + CSRF header; create, approve, reject and expire are in the audit log (user-filed requests with `by: user:<name>`, the session method and the score).
  - Why a sample request only from a voice session and only with a sample that passes verification: the admin cannot listen to the recording (it is never stored), so the server check is the only evidence that the sample is the account owner's voice. A PIN session is the weakest path (PIN fallback after forced voice rejections, section 8 security notes); if it could add samples, an attacker who took over the PIN could shift the mean template towards their own voice, one approved sample at a time. Requiring a voice session and a passing score bounds a sample to voices the current template already accepts, and the admin approval adds a human step. It cannot remove drift entirely: an impostor accepted by the current template (a false accept) could still file a sample, which is why every sample needs approval and is audited with its score.
  - Why re-enrollment only in person: it replaces the template, so a remote request would let whoever holds the session choose the new voice. The request only asks the admin to do it at the station, where identity is confirmed and the recording goes through the station audio path.
  - Why rejected samples count as failed voice attempts and requests have a daily cap: without it the sample request would be an oracle that bypasses the login limit of `voice_max_attempts` (3) attempts. A holder of a voice session (e.g. a session left open, or a borrowed device) could submit any number of recordings and learn from accepted / rejected which voices or replayed recordings pass ECAPA and the CM, then use the winning recording for future voice logins, while every login attempt is limited and leads to the PIN. Counting each rejection in the login counter gives the oracle the same budget as the login itself, and `max_per_day` bounds requests (and ECAPA/CM work) per account even when samples pass. The user still learns pass/fail of each sample (unavoidable: the request is either pending or rejected), but never which check failed, which matches the policy of no rejection reasons for ordinary users.
  - Checked in the browser pane on a temporary copy of `data/api/voice_access.db` (SQLite backup API, read-only; temporary admin, test user enrolled from a synthetic 220 Hz tone and test sessions inserted into the copy, because a voice login with real Whisper cannot pass on a tone; copy deleted, real DB hash unchanged), real models, synthetic 220 Hz microphone (before the CM check, lockout counting and daily limit were added; those are covered by the tests only): PIN session -> "Dograj próbkę" disabled and API 403; re-enrollment request -> pending on the account page -> rejected with a note in "Wnioski" -> note shown on the account page; voice session, 23 s sample (cosine against the test user's own tone template, not spk01) -> pending -> approved -> "Próbki" 1 -> 2; re-enrollment request -> "Zarejestruj od nowa" from "Wnioski" -> request approved, "Próbki" 1; every step in "Dziennik zmian"; no page overflow at 375 px. Not verified: a real microphone and a real voice login.
- The protected files demo was removed: it protected only access through the application, not the files on disk.
- Not done, by decision:
  - **No rejection reasons for ordinary users.** A refused voice login keeps the generic message; naming the failed check (speaker, digits or CM) would tell an attacker which check to work around (e.g. that a replay passed the speaker check and only the CM stopped it). The three checks are shown only in the admin views.
  - No research conclusions in chart captions: the charts carry only the threshold line and the legend; conclusions belong to the thesis text with the offline results.
  - No extra restriction of the panel to 127.0.0.1: the server already listens only on `api.host` = 127.0.0.1.
- Panel changes checked in the browser pane against the built frontend on a temporary copy of `data/api/voice_access.db` (copy made with the SQLite backup API in read-only mode, deleted afterwards; the real DB hash was unchanged): every page at 1440 px and 375 px without page overflow or JavaScript errors, light and dark theme; daily source switch, `k/n (za mało prób)`, "Sprzed migracji" filter, pinned column with horizontal scroll, "Ustaw PIN" for a user without a PIN, three rejected voice logins (synthetic tone, real models) -> PIN login -> account page with "były 3 nieudane próby", "Wyniki ewaluacji" from `tables_v3/tables.json`. Not verified: the microphone check with a real microphone.
- Checks: `npm run typecheck`, `npm run lint` (eslint), `npm test` (vitest: PIN pad, countdown, API error mapping, quality hints, plurals, path shortening, audit pairs, check badges), `npm run build`. Checked in a headless browser pane against the API with the built frontend on a temporary copy of `data/api/voice_access.db` (deleted afterwards; the real DB was not modified): every page loads in light and dark theme at 1440 px and 375 px without JavaScript errors or page overflow; the only console entries are the browser's network log of intended 401/403 API refusals (session probe before login, rejected PIN/voice attempts). PIN fallback, wrong PIN with attempts left, PIN login and the dashboard were exercised end to end with the real models (synthetic tone recordings). Not verified: microphone capture (level meter, waveform, MediaRecorder upload) in a real browser with a real microphone.

Security notes:
- **The PIN is the weakest factor.** Anyone who knows a login can reach `pin_required` by submitting `voice_max_attempts` bad recordings, so the PIN alone grants a session. With a uniformly chosen 4-digit PIN and `pin_max_attempts` = 3, an online guesser succeeds with probability at most 3/10^4 per lock cycle (slightly more, 3/(10^4 - rejected), with the trivial-PIN list; real PIN choice is not uniform, which the list only partly mitigates). The lockout bounds the guess rate: with `lock_minutes` = L, at most 3 guesses per L minutes per account; with `lock_minutes` = 0, 3 guesses in total until an admin unlocks. Longer PINs (`pin_length_min`) reduce the chance by a factor of 10 per digit.
- Lockout lets an attacker who knows a login lock that account (denial of service); `lock_minutes` > 0 limits it.
- `/challenge` and `/verify` return scores outside the lockout, so they were a hill-climbing oracle while public; they now need an admin session and the CSRF header. An admin can still probe scores through them (by design: operator console).
- `attempts_remaining` on a counted PIN failure tells the caller that the login is in `pin_required`; reaching that point already requires forcing `voice_max_attempts` voice rejections on a known login, and each such probe costs one PIN attempt of the lock cycle.
- Unknown accounts still cost one argon2 verification (no timing difference); login responses never include biometric scores; no TLS (localhost), so set `cookie_secure: true` behind HTTPS. No per-IP rate limiting.

Checklist:
- [x] Roles, argon2id hashing, admin bootstrap CLI (`src/api/security.py`, `src/api/admin.py`; `argon2-cffi` in `requirements.txt`, lock regenerated: only `argon2-cffi` and `argon2-cffi-bindings` added)
- [x] Admin-only enrollment with PIN rules (`POST /admin/users`, `auth.pin`)
- [x] Voice login, PIN fallback, lockout, sessions, CSRF header (`src/api/auth.py`, `src/api/routes_auth.py`)
- [x] Settings with server-side ranges, read-only biometric view, audit (`src/api/settings.py`, `src/api/admin_ops.py`)
- [x] Admin API: users, unlock, reset PIN, delete with cascade warning, attempts, stats, audit
- [x] Additive migration; CM threshold and git commit stored per attempt
- [x] Tests (`tests/test_auth.py`: voice fails -> PIN -> success, PIN fails -> locked -> admin unlock, lockout timing with a fake clock, settings validation, 401/403, CSRF, no secrets in DB or logs, migration, login decision equal to `/verify`; mocked ECAPA/Whisper)
- [x] Security fix: `/challenge` and `/verify` admin-only with CSRF (score oracle closed); login failures carry only `next_step`, `attempts_remaining`, `locked_until`; `GET /auth/me/attempts` (tests in `tests/test_auth.py`)
- [x] Auth UI (`frontend/`, see below): login, PIN fallback, lock screen, user dashboard, admin panel, operator test mode
- [x] Panel review fixes: plurals, check badges, pre-migration source, pinned column, PIN warning, `rate_min_n`, paths, colour map, daily source switch, audit pairs, texts (tests in `tests/test_auth.py`, `frontend/src/test/panel-helpers.test.ts`)
- [x] Panel additions: "Wyniki ewaluacji" from `tables.json` (`results/thesis/tables_v3/`), test series counter, failed logins since last login, microphone check
- [x] "Wyniki ewaluacji" redesign on `results/thesis/tables_v4/tables.json` (highlights, question sections, CI bars by direction, charts with CI, T4 controls toggle, collapsed sources, glossary); checked in the browser pane at 1440 px and 375 px (no page overflow, no JavaScript errors), light and dark theme, PL and EN, against an API on a temporary empty DB with a temporary test admin (deleted afterwards)
- [x] Enrollment requests: `enroll_requests` table (additive), user sample request (voice session, speech minimum, ECAPA AND CM as in `/verify` without digits; rejection counts in the voice lockout counter; `max_per_day`, 429) and re-enrollment request, admin "Wnioski" (approve via the add-sample code, reject with note, re-enrollment via "Zarejestruj od nowa"), expiry, audit; tests in `tests/test_auth.py` (PIN session 403, below threshold rejected, rejected by the CM with the reason hidden from the user, rejected samples count as voice failures and lock to `pin_required`, daily limit 429, short speech 422, second pending 409, approve n + 1, reject keeps template, expiry, 401/403, CSRF, audit, cascade) and `frontend/src/test/enroll-requests.test.ts`
- [x] Enrollment quality: `api.min_enroll_speech_seconds` (VAD speech, 422) on `/enroll` and `/admin/users`; "Dodaj próbkę" and "Zarejestruj od nowa" (admin + CSRF, audited); tests in `tests/test_auth.py` (short speech, silence, add -> n + 1, re-enroll -> 1, 401/403, audit) and `tests/test_audio.py`

## 9. New recording series `multi1`

Several new speakers, recorded and analysed by documents written before the first recording:
`RECORDING_PROTOCOL.md` (section "Seria multi1"), `docs/ANALYSIS_PLAN.md`, `docs/REQUIREMENTS.md` (WF-xx, WN-xx), `docs/consent_form.md`.

- Separate root and index (`data/raw/own_multi1`, `own_corpus.series.multi1`); the first corpus is closed (`own_corpus.closed`) and its results stay valid. Existing evaluation CLIs read `paths.own_root` (first corpus) only.
- Digit strings come from the API challenge generator (`challenge.*`); index rows carry `series`, `recorded_at`, `condition`, `mic`, `room`.
- `src.data.freeze` records commit, config, model checksums and thresholds before the first speaker; recorders and `src.eval.live_log` refuse to run if anything changed.
- Public results are aggregate metrics only (`.gitignore`, `results/*/multi1_*/`).

Checklist:
- [x] Protocol, analysis plan, requirements, consent form
- [x] Recorders, freeze, live log, bounds and verdicts (`src/eval/criteria.py`) + unit tests (`tests/test_series.py`)
- [x] Sample size design (`results/series_design/multi1_design/`)
- [x] Separate stage before recording (branch `feature/pre-multi1`, merged into `main`):
  - [x] Voice templates and pending request samples encrypted (`src/api/template_crypto.py`, AES-256-GCM, key file outside the repo), migration with a backup (`python -m src.api.admin encrypt-db`), limits and key loss in `docs/SECURITY.md`
  - [x] Enrollment quality on every route (`src/verification/enroll_quality.py`, `api.enroll_quality`) and the `enroll_attempts` log; thresholds measured in `results/enroll_quality/pre_multi1/`
  - [x] PIN: default minimum 6 digits, weak PINs refused (`auth.pin`)
  - [x] PIN session: 5 minutes, no PIN change, no enrollment requests; admin unlock after repeated PIN logins or lockouts left as further work (`docs/SECURITY.md`)
  - [x] Recording without speech: readable 400 instead of error 500; not an attempt, not counted (`no_audio` in the protocol)
  - [x] Times per stage and browser times per attempt (statistics only), CPU/RAM script (`src/eval/resource_usage.py`)
  - [x] Slow attempts measured (`results/slow_attempts/`), models warmed up at server start (`api.warmup_at_start`)
  - [x] Deletion of one person's data (`src/data/delete_person.py`)
  - [x] API documentation off by default (`api.docs_enabled`), `--config` for the API and its tools
  - [x] Scores, digits and decisions identical before and after on the existing recordings (`results/regression/pre_multi1_after/`, after the last changes `results/regression/pre_multi1_final/`)
- [x] Real database migrated (`encrypt-db`), key copied offline
- [x] Analysis script for `docs/ANALYSIS_PLAN.md` (before the freeze: code in `src/` must not change during the series): `src/eval/series_analysis.py`, requirements table `src/eval/requirements_table.py`; tested on made-up data only (`tests/synthetic_series.py`)
- [x] Coverage of the bounds simulated, a simulation and not a research result (`results/series_design/multi1_coverage_simulation/`); a stricter FAR rule simulated and not adopted (`results/series_design/multi1_far_rule_comparison/`)
- [x] Command for the optional retraining written, not run (`src/eval/retrain_cm.py`)
- [x] First rehearsal (`spk01`, data outside the repo); fixes before the freeze: microphone opened before the cue and edge warning (`src/data/mic.py`), microphone test (`src/data/mic_test.py`), live log shows each attempt before asking, black and white threshold figure, Word layout (`docs/ANALYSIS_PLAN.md`, section 13)
- [x] Second, short rehearsal of the fixes and of the parts left out of the first one, except the `other_mic` replays; after it: replays and the rest of a begun session on another day give a warning instead of a refusal, the report counts replays from another day (`docs/ANALYSIS_PLAN.md`, section 13)
- [x] Replays compared with their source clips before they are accepted, sound only, warning only (`src/data/replay_check.py`, `own_corpus.replay.check`): last change of the recorders before the freeze
- [x] Third, short rehearsal: `other_mic` replays and the new warning; no code change needed, the fixed USB microphone setup and how to tell a rumble from cut speech are in the protocol
- [x] Warnings of the replay check counted in the first corpus, aggregates only (`src/eval/replay_check_stats.py`, `results/replay_check/own_spk01/`): 42 of 120 Bluetooth speaker replays have a missing start, none of the phone and tablet replays. These are warnings; `verification` in the same file confirms them without the check (waveform alignment and plain levels). Limitation of the first corpus for the thesis: some of these replays trained the CM. No old recording or result changed
- [ ] `start_approved: true`, freeze committed (`results/series/multi1/`)
- [ ] Recordings and live test
- [ ] Analysis with the frozen system; criteria verdicts
- [ ] Optional: retrained CM, speaker-disjoint
