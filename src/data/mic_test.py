"""Check that the start of a recording is not lost. Nothing is saved; no freeze is needed.

Say one short word right after SPEAK in every round. For each round the program prints how long the
microphone needed to deliver its first samples (a program that shows the cue before opening the
microphone loses that much) and where the loud part of the clip begins.

    python -m src.data.mic_test --config data/rehearsal2/rehearsal.yaml
"""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np

from src.config import DEFAULT_CONFIG_PATH, load_config
from src.data.mic import (
    Microphone,
    MicrophoneError,
    edge_warnings,
    loud_runs,
    record_clip,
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="e.g. a rehearsal config")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    rec, sr = cfg["own_corpus"]["recording"], int(cfg["audio"]["sample_rate"])
    rounds = int(rec["mic_test"]["rounds"])
    print(f"System input: {input_device_name()}. Nothing is saved.")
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
