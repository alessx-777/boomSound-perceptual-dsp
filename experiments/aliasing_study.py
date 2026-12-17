"""Aliasing of the virtual_bass NLDs vs oversampling.

Fundamentals are chosen so they do NOT divide the sample rate: otherwise
aliases land exactly on harmonics and the measurement cannot see them (the
mistake behind an earlier "< -100 dB without oversampling" claim).

Writes aliasing.csv: off-series energy share (dB) for each NLD, drive,
cutoff case and oversampling factor. Expected: full_wave falls about 12 dB
per doubling (cutoff 250 Hz, f0 211.7 Hz: about -74.6 dB at 1x, -86.6 dB
at 2x); arctan shows no oversampling dependence.
"""
import csv

import numpy as np

from backend.dsp.audio_engine import AudioBuffer
from backend.dsp.virtual_bass import VirtualBassSpec, generate_harmonics
from experiments.common import FS, off_series_db, out_dir, time_axis

CASES = [(47.3, dict(cutoff_hz=80.0, upper_hz=320.0)), (211.7, dict(cutoff_hz=250.0, upper_hz=2000.0))]
NLDS = [("full_wave", 4.0), ("arctan", 4.0), ("arctan", 20.0), ("mixed", 20.0)]


def main() -> None:
    out = out_dir(__doc__.splitlines()[0])
    t = time_axis()
    rows = []
    for f0, case in CASES:
        x = AudioBuffer(0.99 * np.sin(2 * np.pi * f0 * t), FS)
        for nld, drive in NLDS:
            row = dict(f0_hz=f0, cutoff_hz=case["cutoff_hz"], upper_hz=case["upper_hz"], nld=nld, drive=drive)
            for k in (1, 2, 4, 8):
                spec = VirtualBassSpec(nld=nld, drive=drive, oversample=k, harmonics_gain_db=0.0, **case)
                row[f"oversample_{k}x_db"] = round(off_series_db(generate_harmonics(x, spec)[1].samples[:, 0], (f0,)), 1)
            rows.append(row)
            print(row)
    with open(out / "aliasing.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()