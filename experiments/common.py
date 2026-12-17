"""Shared signals and measurements for the experiment scripts.

Every script here is deterministic (fixed frequencies, fixed seeds) and
writes CSV files that reproduce the figures quoted in the module docs.
Run from the repository root:  python -m experiments.<script> [--out DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

FS = 48000
# Analysis window rule: whole cycles (12 s signals, frequencies on a 0.1 Hz
# grid, analysis over 1..11 s) and clear of both signal ends. Analysing up to
# the end once put a false -33 dB floor under every spectral figure.
SIGNAL_SECONDS = 12
WINDOW = (1 * FS, 11 * FS)
BASE = dict(cutoff_hz=80.0, bass_min_hz=20.0, upper_hz=320.0, harmonics_gain_db=0.0)


def out_dir(description: str) -> Path:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--out", default="experiments/out", help="folder for the CSV files")
    path = Path(parser.parse_args().out)
    path.mkdir(parents=True, exist_ok=True)
    return path


def time_axis(seconds: float = SIGNAL_SECONDS) -> np.ndarray:
    return np.arange(int(FS * seconds)) / FS


def off_series_db(y: np.ndarray, fundamentals, window=WINDOW, tol: float = 0.05) -> float:
    """Share (dB) of energy in y[window] that is off every fundamental's harmonic series."""
    seg = np.asarray(y)[window[0]: window[1]]
    power = np.abs(np.fft.rfft(seg)) ** 2
    freqs = np.fft.rfftfreq(seg.size, 1 / FS)
    on = np.zeros(freqs.size, bool)
    for f0 in fundamentals:
        for m in range(1, int(FS / 2 / f0) + 1):
            on |= np.abs(freqs - m * f0) < tol
    return float(10 * np.log10(max(power[~on].sum(), 1e-300) / power.sum()))


def kick_track(seconds: float = 6.0, period: float = 0.75, first: float = 0.5):
    """Pitch sweep 120 -> 50 Hz in 30 ms, 150 ms decay, a hit every `period` s."""
    x = np.zeros(int(FS * seconds))
    t = np.arange(int(0.6 * FS)) / FS
    hit = 0.8 * np.sin(2 * np.pi * np.cumsum(50 + 70 * np.exp(-t / 0.03)) / FS) * np.exp(-t / 0.15)
    onsets, s = [], first
    while s + 0.6 < seconds:
        i = int(s * FS)
        x[i:i + hit.size] += hit
        onsets.append(i)
        s += period
    return x, onsets