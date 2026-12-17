"""Two-tone intermodulation: NLD, crossover multiband, spectral, ideal.

Writes:
  imd_two_tones.csv   35 Hz + one of 9 intervals (semitone .. octave), second
                      tone at 0/-6/-12/-20 dB, 3 NLD timbres; columns are the
                      off-series energy share (dB) for each method
  imd_separability.csv  two equal tones 40 Hz and 40 + d Hz, d = 1..30 Hz

Methods: "single band" = virtual_bass as is; "2/3 bands" = the bass band split
by LR4 crossovers (log-spaced between bass_min and cutoff), each band through
virtual_bass alone, summed; "spectral 8192/16384" = spectral_bass; "ideal" =
each tone through virtual_bass alone, summed (no intermodulation possible).

Expected medians over the 8 non-octave intervals, equal tones, mixed:
single band -0.2 dB, 3 bands -0.75, spectral 8192 about -35, 16384 about -62,
ideal about -118. Runtime: about 11 minutes.
"""
import csv
import math

import numpy as np

from backend.dsp.audio_engine import AudioBuffer
from backend.dsp.filters import FilterChain, FilterSpec
from backend.dsp.spectral_bass import SpectralBassSpec, generate_harmonics as spectral_harmonics
from backend.dsp.virtual_bass import VirtualBassSpec, generate_harmonics as nld_harmonics
from experiments.common import BASE, FS, off_series_db, out_dir, time_axis

F1 = 35.0
INTERVALS = [("semitone", 37.1), ("minor third", 41.6), ("major third", 44.1), ("fourth", 46.7),
             ("tritone", 49.5), ("fifth", 52.5), ("minor sixth", 55.6), ("major sixth", 58.9), ("octave", 70.0)]
LEVELS_DB = [0, -6, -12, -20]
SPLITS = {"2 bands": [20, math.sqrt(20 * 80), 80], "3 bands": [20, 20 * 4 ** (1 / 3), 20 * 4 ** (2 / 3), 80]}


def nld_path(x, nld, bands=None):
    spec = VirtualBassSpec(nld=nld, **BASE)
    if not bands:
        return nld_harmonics(AudioBuffer(x, FS), spec)[1].samples[:, 0]
    total, inner = 0.0, bands[1:-1]
    for i in range(len(bands) - 1):
        chain = []
        if i > 0:
            chain.append(FilterSpec("highpass", inner[i - 1], order=4, alignment="linkwitz_riley"))
        if i < len(inner):
            chain.append(FilterSpec("lowpass", inner[i], order=4, alignment="linkwitz_riley"))
        xb = FilterChain(chain).apply(AudioBuffer(x, FS)).samples[:, 0]
        total = total + nld_harmonics(AudioBuffer(xb, FS), spec)[1].samples[:, 0]
    return total


def spectral_path(x, nld, size):
    return spectral_harmonics(AudioBuffer(x, FS), SpectralBassSpec(nld=nld, fft_size=size, **BASE))[1].samples[:, 0]


def write(path, rows):
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    out = out_dir(__doc__.splitlines()[0])
    t = time_axis()
    rows = []
    for nld in ("full_wave", "arctan", "mixed"):
        for name, f2 in INTERVALS:
            for level in LEVELS_DB:
                x1 = 0.3 * np.sin(2 * np.pi * F1 * t)
                x2 = 0.3 * 10 ** (level / 20) * np.sin(2 * np.pi * f2 * t)
                x, tones = x1 + x2, (F1, f2)
                row = dict(nld=nld, interval=name, f1_hz=F1, f2_hz=f2, tone2_db=level,
                           single_band=round(off_series_db(nld_path(x, nld), tones), 1))
                for label, bands in SPLITS.items():
                    row[label.replace(" ", "_")] = round(off_series_db(nld_path(x, nld, bands), tones), 1)
                for size in (8192, 16384):
                    row[f"spectral_{size}"] = round(off_series_db(spectral_path(x, nld, size), tones), 1)
                row["ideal"] = round(off_series_db(nld_path(x1, nld) + nld_path(x2, nld), tones), 1)
                rows.append(row)
                print(row)
    write(out / "imd_two_tones.csv", rows)

    sep = []
    for d in [1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 25, 30]:
        f2 = 40.0 + d
        x = 0.3 * np.sin(2 * np.pi * 40.0 * t) + 0.3 * np.sin(2 * np.pi * f2 * t)
        sep.append(dict(spacing_hz=d, f2_hz=f2,
                        nld_mixed=round(off_series_db(nld_path(x, "mixed"), (40.0, f2)), 1),
                        spectral_8192=round(off_series_db(spectral_path(x, "mixed", 8192), (40.0, f2)), 1),
                        spectral_16384=round(off_series_db(spectral_path(x, "mixed", 16384), (40.0, f2)), 1)))
        print(sep[-1])
    write(out / "imd_separability.csv", sep)


if __name__ == "__main__":
    main()