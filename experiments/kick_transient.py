"""Transient smearing on a synthetic kick: NLD vs spectral 8192 / 16384, without and with transient restoration.

The harmonic path of each method is advanced by the same path offset that
virtual_bass / spectral_bass remove in "offline" mode, then measured around
each hit (first and last hits skipped):

  pre_echo_db        energy in the 100 ms before the hit vs the 300 ms after
  attack_to_half_ms  time from the hit to half the harmonic envelope's peak
  time_to_peak_ms    time from the hit to the envelope's peak
  harmonics_rms_dbfs level of the harmonics in the 300 ms after the hit

Expected: NLD attack 0 ms, peak 55 ms; spectral 8192 attack ~33 ms, peak
~73 ms; 16384 attack ~19 ms, peak ~130 ms. With transient_restore=1 (defaults):
8192 attack ~1.9 ms, peak ~56 ms, pre-echo ~-24 dB; 16384 attack ~1.4 ms,
peak ~57 ms, pre-echo ~-23 dB. The NLD's -19 dB
pre-echo comes from aligning at one reference frequency while the kick sweeps.
"""
import csv

import numpy as np

from backend.dsp.audio_engine import AudioBuffer
from backend.dsp.spectral_bass import SpectralBassSpec, generate_harmonics as spectral_harmonics
from backend.dsp.virtual_bass import VirtualBassSpec, generate_harmonics as nld_harmonics, path_offset_samples
from experiments.common import BASE, FS, kick_track, out_dir


def envelope(y, ms=2.0):
    w = int(FS * ms / 1000)
    return np.sqrt(np.convolve(y ** 2, np.ones(w) / w, mode="same"))


def main() -> None:
    out = out_dir(__doc__.splitlines()[0])
    x, onsets = kick_track()
    rows = []
    for method in ("NLD (mixed)", "spectral 8192", "spectral 16384",
                   "spectral 8192 restore", "spectral 16384 restore"):
        if method.startswith("NLD"):
            spec = VirtualBassSpec(**BASE)
            h = nld_harmonics(AudioBuffer(x, FS), spec)[1].samples[:, 0]
        else:
            sspec = SpectralBassSpec(fft_size=int(method.split()[1]),
                                     transient_restore=1.0 if method.endswith("restore") else 0.0, **BASE)
            h = spectral_harmonics(AudioBuffer(x, FS), sspec)[1].samples[:, 0]
            spec = sspec.as_virtual_bass()
        shift = path_offset_samples(spec, FS)
        h = np.concatenate([h[shift:], np.zeros(shift)])
        env = envelope(h)
        pre, attack, peak, level = [], [], [], []
        for i in onsets[1:-1]:
            after, before = slice(i, i + int(0.3 * FS)), slice(i - int(0.1 * FS), i - int(0.002 * FS))
            e_after, e_before = np.sum(h[after] ** 2), np.sum(h[before] ** 2)
            pre.append(10 * np.log10(max(e_before, 1e-300) / e_after))
            seg = env[after]
            attack.append(1000 * np.argmax(seg >= 0.5 * seg.max()) / FS)
            peak.append(1000 * np.argmax(seg) / FS)
            level.append(10 * np.log10(e_after / (0.3 * FS)))
        rows.append(dict(method=method, pre_echo_db=round(float(np.median(pre)), 1),
                         attack_to_half_ms=round(float(np.median(attack)), 1),
                         time_to_peak_ms=round(float(np.median(peak)), 1),
                         harmonics_rms_dbfs=round(float(np.median(level)), 1)))
        print(rows[-1])
    with open(out / "kick_transient.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()