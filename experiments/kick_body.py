"""Where does a kick's body go? Band energy of the kick through each candidate.

    python -m experiments.kick_body [--out results/kick_body]

For each candidate (same processing, speaker simulation and LUFS level
matching as render_candidates), around every hit of a synthetic kick, in the
80-150 Hz band (the kick's body, which the speaker plays):

  attack_db    energy 0-20 ms after the hit
  body_db      energy 20-100 ms
  decay_db     energy 100-200 ms
  att_body_db  attack minus body: the shape of the hit
  tail_db      decay minus body (same candidate): how long the hit rings in the band
  contrast_db  body minus the band's energy 5-100 ms BEFORE the hit: how
               much the kick stands out from what fills the band anyway

attack/body/decay are in dB relative to the original (speaker-cut input,
matched the same way), so "+2" means 2 dB more than the unprocessed kick.
Medians over the hits. Two scenes: the kick alone, and the kick over a held
45 Hz bass note, whose harmonics (90, 135 Hz) fall in the kick's band.

Synthetic signals: they show where energy moves, not how a given track will
sound. Runs in about a minute.
"""
from __future__ import annotations

import argparse
import csv

import numpy as np
from scipy.signal import butter, sosfiltfilt

from backend.dsp.audio_engine import AudioBuffer
from backend.dsp.levels import match_levels
from pathlib import Path

from experiments.common import FS, kick_track
from experiments.render_candidates import ORIGINAL_NAME, build_candidates

BAND_HZ = (80.0, 150.0)
WINDOWS_MS = {"attack": (0, 20), "body": (20, 100), "decay": (100, 200), "before": (-100, -5)}
CANDIDATES = ("eq", "spectral_8192_tr", "hybrid_8192", "hybrid_8192+pk3", "hybrid_8192+pk6",
              "hybrid_8192+sh3", "hybrid_8192+g-9")
NOTE_HZ, NOTE_AMP = 45.0, 0.15


def scenes(seconds: float = 8.0) -> dict[str, tuple[AudioBuffer, list[int]]]:
    kick, onsets = kick_track(seconds=seconds)
    note = NOTE_AMP * np.sin(2 * np.pi * NOTE_HZ * np.arange(kick.size) / FS)
    return {"kick alone": (AudioBuffer(kick[:, None], FS), onsets),
            "kick over a held 45 Hz note": (AudioBuffer((kick + note)[:, None], FS), onsets)}


def window_db(band: np.ndarray, onsets: list[int], window: tuple[int, int]) -> float:
    lo, hi = (int(ms * FS / 1000) for ms in window)
    energies = [np.sum(band[i + lo: i + hi] ** 2) for i in onsets[1:-1]]
    return float(10 * np.log10(max(np.median(energies), 1e-300)))


def measure(audio: AudioBuffer, onsets: list[int], methods=CANDIDATES) -> list[dict]:
    candidates, _ = build_candidates(audio, methods, ("keep",), 80.0, 80.0)
    names = list(candidates)
    matched, _ = match_levels([candidates[n] for n in names], method="lufs", ceiling_dbtp=-1.0)
    sos = butter(4, BAND_HZ, btype="bandpass", fs=FS, output="sos")
    raw = {}
    for name, buf in zip(names, matched):
        band = sosfiltfilt(sos, buf.samples[:, 0])
        raw[name] = {w: window_db(band, onsets, span) for w, span in WINDOWS_MS.items()}
    ref = raw[ORIGINAL_NAME]
    rows = []
    for name in names:
        r = raw[name]
        rows.append({
            "candidate": name,
            "attack_db": round(r["attack"] - ref["attack"], 2),
            "body_db": round(r["body"] - ref["body"], 2),
            "decay_db": round(r["decay"] - ref["decay"], 2),
            "att_body_db": round(r["attack"] - r["body"], 2),
            "tail_db": round(r["decay"] - r["body"], 2),
            "contrast_db": round(r["body"] - r["before"], 2),
        })
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default="experiments/out", help="folder for kick_body.csv")
    folder = Path(p.parse_args().out)
    folder.mkdir(parents=True, exist_ok=True)
    fields = ["scene", "candidate", "attack_db", "body_db", "decay_db", "att_body_db", "tail_db", "contrast_db"]
    with open(folder / "kick_body.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for scene, (audio, onsets) in scenes().items():
            print(f"\n{scene}  (band {BAND_HZ[0]:g}-{BAND_HZ[1]:g} Hz; attack/body/decay in dB vs the original)")
            print(f"  {'candidate':54s} {'attack':>7s} {'body':>6s} {'decay':>6s} {'att-body':>8s} {'tail':>6s} {'contrast':>8s}")
            for row in measure(audio, onsets):
                writer.writerow({"scene": scene, **row})
                print(f"  {row['candidate']:54s} {row['attack_db']:+7.1f} {row['body_db']:+6.1f} "
                      f"{row['decay_db']:+6.1f} {row['att_body_db']:8.1f} {row['tail_db']:6.1f} {row['contrast_db']:8.1f}")
    print(f"\nWrote {folder / 'kick_body.csv'}")


if __name__ == "__main__":
    main()