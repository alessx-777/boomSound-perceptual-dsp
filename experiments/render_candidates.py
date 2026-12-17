"""Render LUFS-matched listening candidates from a music file.

    python -m experiments.render_candidates song.wav --out listening/song
    python -m experiments.render_candidates song.wav --out listening/song --blind --start 30 --seconds 20

Candidates (--methods name -> file name; all through the same speaker
simulation, see below):
  (always)            originale__tagliato-dalla-cassa   the input, nothing added
  nld                 NLD                               virtual_bass (mixed timbre)
  spectral_8192       spettrale                         spectral_bass, fft 8192
  spectral_16384      spettrale-16k                     spectral_bass, fft 16384
  spectral_8192_tr    spettrale+attacchi                ... + transient_restore 1
  spectral_16384_tr   spettrale-16k+attacchi            (attacks given back on onsets)
  spectral_8192_trw   spettrale+attacchi-rilevaLargo    ... onsets also looked for
                                                        above the cutoff (kick
                                                        over a held bass note)
  spectral_8192_trwg  spettrale+attacchi-rilevaLargo-antibattimento
                                                        ... + beat_guard_ms 100
  hybrid_8192         ibrido-rilevaSub                  hybrid_bass: NLD for 60 ms
                                                        on each attack, spettrale+
                                                        attacchi elsewhere; onsets
                                                        from the sub only
  hybrid_8192_w       ibrido-rilevaLargo                the same, onsets also
                                                        above the cutoff
  eq                  EQ-convenzionale__boost+6dB       benchmark: a low shelf at
                                                        2x the speaker cutoff, no
                                                        harmonics (--eq-gain)
  (always)            riferimento__senza-taglio         the input WITHOUT speaker
                                                        simulation (an anchor, not
                                                        a candidate to judge)
--cutoff is the virtual bass crossover; --speaker the simulated speaker's
cutoff (default: the same). --out must be a new or empty folder, or add
--overwrite to delete an earlier render's WAV/JSON files there.
Modifiers, added to any method but eq (e.g. hybrid_8192+pk3, hybrid_8192+g-9):
  +pkN   peaking EQ of N dB at 110 Hz, Q 1, on the dry path only (the kick's body)
  +shN   low shelf of N dB at 2x the speaker cutoff, Q 0.7, on the dry path only
  +gN    harmonics gain N dB instead of --gain
Each processed file name ends in how much original sub its dry path keeps:
__subTagliato (cut), __subPieno (keep) or __sub-3dB (a dB value).

Speaker simulation: a 4th-order Butterworth high-pass at --cutoff applied to
every candidate except riferimento__senza-taglio. Without it, in headphones the
fundamental still reaches the ear and the comparison measures nothing.

Variants. --methods picks the processors (any of those above; default
nld,spectral_8192,spectral_8192_tr: the punch reference, spectral without and
with transient restoration) and --dry how much original bass each
keeps in its dry path, one or more of:
  cut     the bass below the cutoff is removed (the default, as before)
  keep    the dry path is left untouched (highpass_dry=False)
  -6      any number of dB from -60 to 0: the bass is kept that much lower
Every method x dry combination becomes a candidate, e.g.
  --methods nld,spectral_8192 --dry=cut,-6,keep   -> 6 candidates + original

All candidates are level-matched with levels.match_levels (default LUFS,
ceiling -1 dBTP), so loudness cannot decide the preference. The settings,
the MatchReport and each processor's report go to render_report.json.

--blind names the files A.wav, B.wav, ... in an order fixed by --seed (the
same seed always gives the same order) and
writes the key to blind_key.json; the console does not print it. Keep
blind_key.json and render_report.json (which also names every file) closed
while listening.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from backend.dsp.audio_engine import AudioBuffer, conform, load_audio, save_audio
from backend.dsp.filters import FilterChain, FilterSpec
from backend.dsp.levels import match_levels
from backend.dsp.hybrid_bass import HybridBassSpec, hybrid_bass
from backend.dsp.spectral_bass import SpectralBassSpec, spectral_bass
from backend.dsp.virtual_bass import VirtualBassSpec, virtual_bass

RATE = 48000


METHODS = ("nld", "spectral_8192", "spectral_16384", "spectral_8192_tr", "spectral_16384_tr",
           "spectral_8192_trw", "spectral_8192_trwg", "hybrid_8192", "hybrid_8192_w", "eq")
RESTORE_OPTIONS = {
    "": {},
    "_tr": dict(transient_restore=1.0),
    "_trw": dict(transient_restore=1.0, onset_detector="wide"),
    "_trwg": dict(transient_restore=1.0, onset_detector="wide", beat_guard_ms=100.0),
}
DEFAULT_METHODS = ("nld", "spectral_8192", "spectral_8192_tr")


# Readable file names: <method>__<how much original sub the dry path keeps>.
METHOD_LABELS = {
    "nld": "NLD",
    "spectral_8192": "spettrale",
    "spectral_16384": "spettrale-16k",
    "spectral_8192_tr": "spettrale+attacchi",
    "spectral_16384_tr": "spettrale-16k+attacchi",
    "spectral_8192_trw": "spettrale+attacchi-rilevaLargo",
    "spectral_8192_trwg": "spettrale+attacchi-rilevaLargo-antibattimento",
    "hybrid_8192": "ibrido-rilevaSub",
    "hybrid_8192_w": "ibrido-rilevaLargo",
}
OUR_FILES = ("*.wav", "blind_key.json", "render_report.json")


def prepare_folder(out: str, overwrite: bool) -> Path:
    """Create the output folder; refuse one with files from an earlier render unless overwrite.

    A file left over from a render with other settings or names would sit in
    the listening folder looking like a candidate. With overwrite, only
    these renders' own files (*.wav, blind_key.json, render_report.json) are
    deleted; anything else in the folder is left alone.
    """
    folder = Path(out)
    old = sorted({f for pattern in OUR_FILES for f in folder.glob(pattern)}) if folder.is_dir() else []
    if old and not overwrite:
        raise SystemExit(f"{folder} already holds {len(old)} file(s) from an earlier render "
                         f"({', '.join(f.name for f in old[:4])}{', ...' if len(old) > 4 else ''}); "
                         "use a new --out folder, or add --overwrite to delete them first")
    for f in old:
        f.unlink()
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def eq_benchmark(audio: AudioBuffer, speaker_hz: float, gain_db: float) -> tuple[AudioBuffer, dict]:
    """The obvious alternative to virtual bass: boost what the speaker can play, add no harmonics.

    A low shelf at twice the speaker cutoff (Q 0.7), gain_db of boost below it.
    """
    chain = FilterChain([FilterSpec("low_shelf", 2 * speaker_hz, q=0.7, gain_db=gain_db)], name="EQ benchmark")
    return chain.apply(audio), {"eq": chain.to_dict()}
ORIGINAL_NAME = "originale__tagliato-dalla-cassa"
REFERENCE_NAME = "riferimento__senza-taglio"


def _dry_label(value: str) -> str:
    if value == "cut":
        return "subTagliato"
    if value == "keep":
        return "subPieno"
    return f"sub{float(value):g}dB"


def candidate_name(method: str, dry: str) -> str:
    return f"{METHOD_LABELS[method]}__{_dry_label(dry)}"


def _dry_settings(value: str) -> dict:
    if value == "cut":
        return {}
    if value == "keep":
        return {"highpass_dry": False}
    try:
        return {"dry_bass_db": float(value)}
    except ValueError:
        raise SystemExit(f"--dry values are cut, keep or a number of dB; got {value!r}") from None


def load_excerpt(path: str, start: float = 0.0, seconds: float | None = None) -> AudioBuffer:
    """The selected excerpt at RATE, with clear messages for the usual mistakes."""
    if not Path(path).is_file():
        raise SystemExit(f"file not found: {path}\n(check the folders in the path; dragging the file into "
                         "the terminal pastes its exact path)")
    try:
        audio = load_audio(path)
    except Exception as err:  # libsndfile reports unreadable formats as "System error"
        raise SystemExit(f"cannot read {Path(path).name}: {err}\n(the file exists; if it is an MP3, "
                         "convert it to WAV, e.g. with Audacity: File > Export > WAV)") from None
    audio = conform(audio, RATE, audio.channels)
    if start < 0 or (seconds is not None and seconds <= 0):
        raise SystemExit("--start must be >= 0 and --seconds > 0")
    if start >= audio.duration:
        raise SystemExit(f"--start {start:g} s is past the end of {Path(path).name} "
                         f"({audio.duration:.1f} s long); pick an earlier start")
    a = int(start * RATE)
    b = audio.frames if seconds is None else min(audio.frames, a + int(seconds * RATE))
    if (b - a) / RATE < 1.0:
        raise SystemExit(f"only {(b - a) / RATE:.2f} s of audio selected; level matching needs at least "
                         "1 s (use an earlier --start or a longer --seconds)")
    return AudioBuffer(audio.samples[a:b], RATE)


PEAK_HZ, PEAK_Q = 110.0, 1.0


def parse_method(m: str) -> tuple[str, dict]:
    """'hybrid_8192+pk3+g-9' -> ('hybrid_8192', {'pk': 3.0, 'g': -9.0}).

    Modifiers (any order, each at most once):
      +pkN   peaking EQ of N dB at 110 Hz (Q 1) on the dry path only (the kick's body)
      +shN   the benchmark's low shelf (2x speaker cutoff, Q 0.7) of N dB on the dry path only
      +gN    harmonics gain N dB instead of --gain
    The EQ goes in as the processor's `boost`, so it stays time-aligned with the harmonics.
    """
    base, *mods = m.split("+")
    if base not in METHODS:
        raise SystemExit(f"unknown method {base!r} in {m!r}; choose from {', '.join(METHODS)}")
    found = {}
    for mod in mods:
        key = next((k for k in ("pk", "sh", "g") if mod.startswith(k)), None)
        try:
            value = float(mod[len(key):]) if key else None
        except ValueError:
            value = None
        if key is None or value is None or key in found:
            raise SystemExit(f"bad modifier {'+' + mod!r} in {m!r}: use +pkN, +shN or +gN, each once")
        found[key] = value
    if base == "eq" and found:
        raise SystemExit(f"{m!r}: the 'eq' benchmark takes no modifiers (use --eq-gain)")
    return base, found


def modifiers_label(mods: dict) -> str:
    parts = []
    if "pk" in mods:
        parts.append(f"+peak{PEAK_HZ:g}Hz{mods['pk']:+g}dB")
    if "sh" in mods:
        parts.append(f"+shelf{mods['sh']:+g}dB")
    if "g" in mods:
        parts.append(f"+armoniche{mods['g']:+g}dB")
    return "".join(parts)


def dry_boost(mods: dict, speaker_hz: float) -> FilterChain | None:
    filters = []
    if "pk" in mods:
        filters.append(FilterSpec("peaking", PEAK_HZ, q=PEAK_Q, gain_db=mods["pk"]))
    if "sh" in mods:
        filters.append(FilterSpec("low_shelf", 2 * speaker_hz, q=0.7, gain_db=mods["sh"]))
    return FilterChain(filters, name="dry-path EQ") if filters else None


def build_candidates(audio: AudioBuffer, methods: tuple[str, ...], dry: tuple[str, ...], cutoff: float,
                     speaker_hz: float, harmonics_gain_db: float = -6.0,
                     eq_gain_db: float = 6.0) -> tuple[dict[str, AudioBuffer], dict]:
    """Every candidate through the speaker simulation, the original first (no reference)."""
    parsed = [parse_method(m) for m in methods]
    speaker = FilterChain([FilterSpec("highpass", speaker_hz, order=4)], name="speaker simulation")
    reports = {}
    candidates = {ORIGINAL_NAME: speaker.apply(audio)}
    for m, mods in parsed:
        if m == "eq":                            # no harmonics, no dry path: one candidate whatever --dry says
            name = f"EQ-convenzionale__boost{eq_gain_db:+g}dB"
            processed, reports[name] = eq_benchmark(audio, speaker_hz, eq_gain_db)
            candidates[name] = speaker.apply(processed)
            continue
        boost = dry_boost(mods, speaker_hz)
        for d in dry:
            settings = dict(cutoff_hz=cutoff, harmonics_gain_db=mods.get("g", harmonics_gain_db), **_dry_settings(d))
            name = f"{METHOD_LABELS[m]}{modifiers_label(mods)}__{_dry_label(d)}"
            if m == "nld":
                processed, reports[name] = virtual_bass(audio, VirtualBassSpec(**settings), boost)
            elif m.startswith("hybrid"):
                detector = "wide" if m.endswith("_w") else "bass"
                sspec = SpectralBassSpec(fft_size=8192, transient_restore=1.0, onset_detector=detector, **settings)
                processed, reports[name] = hybrid_bass(audio, HybridBassSpec(spectral=sspec), boost)
            else:
                _, size, *suffix = m.split("_")
                restore = RESTORE_OPTIONS["_" + suffix[0] if suffix else ""]
                processed, reports[name] = spectral_bass(
                    audio, SpectralBassSpec(fft_size=int(size), **restore, **settings), boost)
            candidates[name] = speaker.apply(processed)
    return candidates, reports


def render(path: str, out: str, cutoff: float = 80.0, method: str = "lufs", ceiling: float = -1.0,
           start: float = 0.0, seconds: float | None = None, blind: bool = False, seed: int = 1,
           harmonics_gain_db: float = -6.0, methods: tuple[str, ...] = DEFAULT_METHODS,
           dry: tuple[str, ...] = ("cut",), speaker_hz: float | None = None, eq_gain_db: float = 6.0,
           overwrite: bool = False) -> dict:
    for m in methods:
        parse_method(m)                          # fail on a typo before loading anything
    audio = load_excerpt(path, start, seconds)
    folder = prepare_folder(out, overwrite)
    speaker_hz = cutoff if speaker_hz is None else speaker_hz
    speaker = FilterChain([FilterSpec("highpass", speaker_hz, order=4)], name="speaker simulation")
    candidates, reports = build_candidates(audio, methods, dry, cutoff, speaker_hz, harmonics_gain_db, eq_gain_db)
    candidates[REFERENCE_NAME] = audio

    names = list(candidates)
    matched, match = match_levels([candidates[n] for n in names], method=method, ceiling_dbtp=ceiling)

    labels = {n: n for n in names}
    if blind:
        order = names[:-1]                       # the full-range anchor keeps its name
        random.Random(seed).shuffle(order)
        labels.update({n: chr(ord("A") + i) for i, n in enumerate(order)})   # up to 26 candidates
        (folder / "blind_key.json").write_text(json.dumps({labels[n]: n for n in order}, indent=2))
    for n, buf in zip(names, matched):
        save_audio(buf, folder / f"{labels[n]}.wav", subtype="PCM_24")

    summary = {
        "input": str(path), "start_s": start, "seconds": round(audio.duration, 3), "sample_rate": RATE,
        "speaker_simulation": speaker.to_dict(), "level_matching": match.to_dict(),
        "candidates_in_matching_order": names, "files": {n: f"{labels[n]}.wav" for n in names},
        "virtual_bass_cutoff_hz": cutoff, "speaker_cutoff_hz": speaker_hz,
        "processor_reports": {k: (v if isinstance(v, dict) else v.to_dict()) for k, v in reports.items()},
    }
    (folder / "render_report.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("input")
    p.add_argument("--out", required=True)
    p.add_argument("--cutoff", type=float, default=80.0, help="virtual bass cutoff in Hz")
    p.add_argument("--speaker", type=float, default=None,
                   help="simulated speaker cutoff in Hz (default: the same as --cutoff)")
    p.add_argument("--eq-gain", type=float, default=6.0, help="boost of the 'eq' benchmark in dB")
    p.add_argument("--overwrite", action="store_true",
                   help="delete the WAV/JSON files of an earlier render in --out first")
    p.add_argument("--method", default="lufs", choices=["lufs", "rms", "peak", "true_peak"])
    p.add_argument("--ceiling", type=float, default=-1.0)
    p.add_argument("--start", type=float, default=0.0, help="seconds")
    p.add_argument("--seconds", type=float, default=None)
    p.add_argument("--gain", type=float, default=-6.0, help="harmonics gain in dB")
    p.add_argument("--blind", action="store_true")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--methods", default=",".join(DEFAULT_METHODS), help="comma-separated, from: " + ",".join(METHODS))
    p.add_argument("--dry", default="cut", help="comma-separated: cut, keep, or dB values such as -6 "
                   "(a list that starts with a negative number needs '=': --dry=-6,keep)")
    a = p.parse_args()
    s = render(a.input, a.out, a.cutoff, a.method, a.ceiling, a.start, a.seconds, a.blind, a.seed, a.gain,
               tuple(x.strip() for x in a.methods.split(",") if x.strip()),
               tuple(x.strip() for x in a.dry.split(",") if x.strip()), a.speaker, a.eq_gain, a.overwrite)
    files = sorted(s["files"].values())
    print(f"Wrote {len(files)} files to {a.out}: {', '.join(files)}")
    if a.blind:
        print("Blind mode: the key is in blind_key.json; render_report.json also names every file. "
              "Open neither until you have finished listening.")
    else:
        print(json.dumps(s["files"], indent=2))


if __name__ == "__main__":
    main()