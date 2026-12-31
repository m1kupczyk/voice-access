"""Check the microphone: start of a recording, and closing. Nothing is saved, no freeze is needed.

Say one short word right after SPEAK in every round. For each round the program prints how long the
microphone needed to deliver its first samples (a program that shows the cue before opening the
microphone loses that much) and where the loud part of the clip begins.

    python -m src.data.mic_test --config data/rehearsal2/rehearsal.yaml

With --cycles the real microphone is opened, recorded and closed many times without speaking; the
first cycle that fails or takes too long ends the test. --playback also plays a quiet tone through
the default output in every cycle, as the recording of replays does.

    python -m src.data.mic_test --cycles 100
    python -m src.data.mic_test --cycles 100 --playback
"""

from __future__ import annotations

import argparse
import time
from statistics import median
from typing import Any

import numpy as np

from src.config import DEFAULT_CONFIG_PATH, load_config
from src.data.mic import (
    Microphone,
    MicrophoneError,
    edge_warnings,
    loud_runs,
    record_clip,
    stuck,
)
from src.data.record import input_device_name


def run_round(rec: dict[str, Any], sample_rate: int) -> str:
    """One recording, judged by loudness only: 'ok', 'cut' or 'no speech'."""
    delay: list[float] = []

    def on_ready(mic: Microphone) -> None:
        delay.append(mic.first_block_s or 0.0)

    wav: np.ndarray = record_clip(rec["mic_test"]["seconds"], sample_rate,
                                  rec["mic_timeout_seconds"], countdown=rec["countdown_seconds"],
                                  on_ready=on_ready)
    runs = loud_runs(wav, sample_rate, rec["edge"])
    print(f"  microphone ready after {1000 * delay[0]:.0f} ms, before the cue")
    if not runs:
        print("  no speech found: speak louder, check the input device")
        return "no speech"
    # the window of the warning is wide on purpose; speech is lost only if it starts with the clip
    cut = runs[0][0] < rec["mic_test"]["min_start_seconds"]
    print(f"  speech from {runs[0][0]:.2f} s on: {'START CUT OFF' if cut else 'whole'}")
    for w in edge_warnings(wav, sample_rate, rec["edge"]):
        print(f"  warning shown when recording a clip: {w}")
    return "cut" if cut else "ok"


def run_cycles(rec: dict[str, Any], sample_rate: int, cycles: int, playback: bool) -> int:
    """Open, record and close `cycles` times. Returns 0 only if every cycle ended in time."""
    t, mics, reason = rec["mic_test"], [], ""
    n = int(t["cycle_seconds"] * sample_rate)
    tone = t["tone_level"] * np.sin(2 * np.pi * t["tone_hz"] * np.arange(n) / sample_rate)
    start = time.perf_counter()
    done = 0
    for i in range(1, cycles + 1):
        try:
            wav = record_clip(t["cycle_seconds"], sample_rate, rec["mic_timeout_seconds"], cue=None,
                              play=tone.astype(np.float32) if playback else None,
                              on_ready=mics.append, limit=t["cycle_timeout_seconds"])
        except MicrophoneError as e:
            reason = str(e)
            break
        if stuck():
            reason = f"stuck: {stuck()}"
        elif len(wav) != n:
            reason = f"{len(wav)} samples instead of {n}"
        elif not wav.any():
            reason = "the microphone sends only zeros"
        if reason:
            break
        done = i
        if i % 10 == 0:
            print(f"  {i}/{cycles}", flush=True)
    for name, x in (("first samples", [m.first_block_s for m in mics]),
                    ("closing", [m.close_s for m in mics])):
        ms = [1000 * v for v in x if v is not None]
        if ms:
            print(f"  {name}: median {median(ms):.0f} ms, longest {max(ms):.0f} ms")
    print(f"{done}/{cycles} cycles complete in {time.perf_counter() - start:.0f} s"
          + (f". STOPPED in cycle {done + 1}: {reason}" if reason else ", every stream closed"))
    return 1 if reason else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="e.g. a rehearsal config")
    ap.add_argument("--cycles", type=int, help="open, record and close this many times, no speech")
    ap.add_argument("--playback", action="store_true", help="with --cycles: play a tone as well")
    args = ap.parse_args(argv)
    if args.playback and args.cycles is None:
        ap.error("--playback needs --cycles")
    if args.cycles is not None and args.cycles < 1:
        ap.error("--cycles must be at least 1")
    cfg = load_config(args.config)
    rec, sr = cfg["own_corpus"]["recording"], int(cfg["audio"]["sample_rate"])
    rounds = int(rec["mic_test"]["rounds"])
    print(f"System input: {input_device_name()}. Nothing is saved.")
    if args.cycles is not None:
        print(f"{args.cycles} cycles, microphone{' and speaker' if args.playback else ' only'}. "
              "No need to speak.")
        return run_cycles(rec, sr, args.cycles, args.playback)
    results = []
    for i in range(1, rounds + 1):
        print(f"Round {i}/{rounds}: say one short word right after SPEAK")
        results.append(run_round(rec, sr))
    ok = results.count("ok")
    print(f"{ok}/{rounds} rounds whole, {results.count('cut')} cut off, "
          f"{results.count('no speech')} without speech")
    return 0 if ok == rounds else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except MicrophoneError as err:
        raise SystemExit(f"Microphone test stopped: {err}") from None
    except KeyboardInterrupt:
        raise SystemExit("\nMicrophone test stopped with Ctrl+C") from None
