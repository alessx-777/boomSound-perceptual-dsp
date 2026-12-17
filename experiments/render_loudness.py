"""Render an excerpt at several playback volumes, with and without loudness compensation.

    python -m experiments.render_loudness song.wav --out listening/loud --start 60 --seconds 20
    python -m experiments.render_loudness song.wav --out listening/loud --volumes=-10,-20,-30

Every file goes through the chain chosen in the listening tests: hybrid_bass
(NLD on attacks, spectral with transient restoration elsewhere), dry path
untouched (subPieno), plus a peaking EQ of --peak dB at 110 Hz on the dry path
(the kick's body; default +4, 0 = off) - "ibrido-rilevaSub+peak110Hz__subPieno" -
and the same speaker simulation as
render_candidates (4th-order high-pass at --speaker, default --cutoff).
--out must be new or empty (or add --overwrite). Files, per volume V:

  vol-20__senza-compensazione   the music turned down by V dB, nothing else
  vol-20__eq                    + the loudness compensation EQ (above the cutoff)
  vol-20__eq+armoniche          + the EQ and the extra virtual-bass harmonics
  riferimento__volume-pieno     the same chain at 0 dB: what the mix sounds like

NOT level-matched: the point is the level. All files share one gain, chosen
so the loudest of them peaks at --ceiling dBFS (true peak), so their levels
relative to each other are exact.

How to listen: play riferimento__volume-pieno and set your headphones to a
loud-but-comfortable level, as when mixing (that is the reference, ~80 phon
by default). Then, WITHOUT touching the volume, play the others. At -20 dB
the compensated versions should keep the bass balance of the reference;
the uncompensated one should sound thin.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from backend.dsp.audio_engine import AudioBuffer, save_audio
from backend.dsp.filters import FilterChain, FilterSpec
from backend.dsp.levels import true_peak_dbtp
from backend.dsp.loudness_compensation import LoudnessSpec, apply, plan, with_harmonics
from backend.dsp.hybrid_bass import HybridBassSpec, hybrid_bass
from backend.dsp.spectral_bass import SpectralBassSpec
from experiments.render_candidates import PEAK_HZ, PEAK_Q, RATE, load_excerpt, prepare_folder


def render(path: str, out: str, volumes: tuple[float, ...] = (-10.0, -20.0, -30.0), cutoff: float = 80.0,
           reference_phon: float = 80.0, harmonics_gain_db: float = -6.0, start: float = 0.0,
           seconds: float | None = None, ceiling: float = -1.0, speaker_hz: float | None = None,
           overwrite: bool = False, peak_db: float = 4.0) -> dict:
    if not volumes or any(v >= 0 for v in volumes):
        raise SystemExit("--volumes must be negative dB values, e.g. --volumes=-10,-20")
    audio = load_excerpt(path, start, seconds)
    folder = prepare_folder(out, overwrite)
    speaker_hz = cutoff if speaker_hz is None else speaker_hz
    speaker = FilterChain([FilterSpec("highpass", speaker_hz, order=4)], name="speaker simulation")
    loud = LoudnessSpec(reference_phon=reference_phon, speaker_cutoff_hz=speaker_hz)
    bass = HybridBassSpec(spectral=SpectralBassSpec(cutoff_hz=cutoff, harmonics_gain_db=harmonics_gain_db,
                                                    transient_restore=1.0, highpass_dry=False))
    body = (FilterChain([FilterSpec("peaking", PEAK_HZ, q=PEAK_Q, gain_db=peak_db)], name="kick body")
            if peak_db != 0 else None)

    processed = hybrid_bass(audio, bass, body)[0]
    files: dict[str, AudioBuffer] = {"riferimento__volume-pieno": speaker.apply(processed)}
    plans = {}
    for v in volumes:
        p = plan(loud, v, RATE)
        plans[f"{v:g}"] = p.to_dict()
        down = AudioBuffer._wrap(processed.samples * 10 ** (v / 20), RATE)
        files[f"vol{v:g}__senza-compensazione"] = speaker.apply(down)
        files[f"vol{v:g}__eq"] = speaker.apply(apply(processed, p))
        richer = hybrid_bass(audio, with_harmonics(bass, p), body)[0]
        files[f"vol{v:g}__eq+armoniche"] = speaker.apply(apply(richer, p))

    loudest = max(true_peak_dbtp(b) for b in files.values() if b.peak > 0)
    gain_db = ceiling - loudest
    for name, buf in files.items():
        save_audio(AudioBuffer._wrap(buf.samples * 10 ** (gain_db / 20), RATE), folder / f"{name}.wav",
                   subtype="PCM_24")
    summary = {"input": str(path), "start_s": start, "seconds": round(audio.duration, 3), "virtual_bass_cutoff_hz": cutoff, "speaker_cutoff_hz": speaker_hz,
               "common_gain_db": round(float(gain_db), 2), "virtual_bass": bass.to_dict(), "peak_110hz_db": peak_db,
               "loudness": loud.to_dict(), "plans": plans, "files": sorted(f"{n}.wav" for n in files)}
    (folder / "render_report.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("input")
    p.add_argument("--out", required=True)
    p.add_argument("--volumes", default="-10,-20,-30",
                   help="comma-separated dB below the reference; write --volumes=-10,-20 (the '=' is needed)")
    p.add_argument("--cutoff", type=float, default=80.0, help="virtual bass cutoff in Hz")
    p.add_argument("--speaker", type=float, default=None,
                   help="simulated speaker cutoff in Hz, also the compensation's (default: --cutoff)")
    p.add_argument("--overwrite", action="store_true",
                   help="delete the WAV/JSON files of an earlier render in --out first")
    p.add_argument("--reference", type=float, default=80.0, help="reference loudness in phon")
    p.add_argument("--gain", type=float, default=-6.0, help="harmonics gain in dB at full volume")
    p.add_argument("--peak", type=float, default=4.0, help="peaking EQ at 110 Hz on the dry path, dB (0 = off)")
    p.add_argument("--start", type=float, default=0.0, help="seconds")
    p.add_argument("--seconds", type=float, default=None)
    p.add_argument("--ceiling", type=float, default=-1.0)
    a = p.parse_args()
    try:
        volumes = tuple(float(x) for x in a.volumes.split(",") if x.strip())
    except ValueError:
        raise SystemExit(f"--volumes must be numbers, got {a.volumes!r}") from None
    s = render(a.input, a.out, volumes, a.cutoff, a.reference, a.gain, a.start, a.seconds, a.ceiling,
               a.speaker, a.overwrite, a.peak)
    print(f"Wrote {len(s['files'])} files to {a.out} (common gain {s['common_gain_db']} dB):")
    for f in s["files"]:
        print("  " + f)
    for v, pl in s["plans"].items():
        shelves = ", ".join(f"{f['freq']:.0f} Hz {f['gain_db']:+.1f} dB" for f in pl["eq"]["filters"])
        print(f"  volume {v} dB: EQ [{shelves}], harmonics +{pl['harmonics_extra_db']:.1f} dB")


if __name__ == "__main__":
    main()