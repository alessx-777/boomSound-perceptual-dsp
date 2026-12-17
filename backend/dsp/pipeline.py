"""boomSound pipeline: the chain chosen in the listening tests, behind one entry point.

    from backend.dsp.pipeline import BoomSoundSpec, process, stems, compensation_table, mix_stems

The chain (defaults = what the listening tests chose):

1. hybrid_bass: NLD harmonics on attacks, spectral (fft 8192, transient
   restoration) everywhere else; onsets from the sub only; stereo linked;
   the dry path keeps the whole original sub ("subPieno", highpass_dry=False);
   harmonics at -6 dB.
2. a peaking EQ on the dry path only, +4 dB at 110 Hz, Q 1: the kick's body
   (listening: +3 and +6 both gave a fuller, rounder kick; kick_body.py:
   contrast over a held bass note 12 -> 14-16.5 dB). It goes in as the
   processor's boost, so it stays time-aligned with the harmonics.
3. optional loudness compensation for a playback volume below the reference
   (loudness_compensation.py): volume gain, a 2-shelf EQ above the speaker
   cutoff and extra harmonics for the deficit below it.

Entry points:
* process(audio, spec, volume_db=0): the finished signal, offline.
* stems(audio, spec): the dry path and the harmonics apart, for a live
  player; dry + harmonics == process(audio, spec, 0) exactly.
* compensation_table(spec, sample_rate): per volume step, the master gain,
  the two low shelves (Web Audio "lowshelf" slope) and the harmonics gain.
* mix_stems(stems, row): what a live player must compute for one table row:
  EQ(gain * (dry + harmonics_gain * harmonics)). Equal to process() at that
  volume within float rounding: the harmonics scale linearly with their gain
  (tested), and the EQ and gain are linear.

Offline only (the spectral STFT and zero-phase steps look ahead). Buffers in,
buffers out: reading and writing files is the caller's job.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .audio_engine import AudioBuffer
from .filters import FilterChain, FilterSpec, _real
from .hybrid_bass import HybridBassReport, HybridBassSpec, hybrid_bass, hybrid_parts
from .levels import lin_to_db, true_peak_dbtp
from .loudness_compensation import CompensationPlan, LoudnessSpec, apply, plan, with_harmonics
from .spectral_bass import SpectralBassSpec

SPEC_FIELDS = ("bass", "body_peak_db", "body_peak_hz", "body_peak_q", "loudness")
DEFAULT_VOLUMES = tuple(float(v) for v in range(0, -61, -1))
RELIABLE_PHON = 20.0


def default_bass() -> HybridBassSpec:
    return HybridBassSpec(spectral=SpectralBassSpec(transient_restore=1.0, highpass_dry=False))


@dataclass(frozen=True)
class BoomSoundSpec:
    """Parameters.

    bass          the hybrid virtual bass (cutoff, timbre, harmonics gain, dry path, detector)
    body_peak_db  peaking EQ on the dry path, dB (default +4; 0 = off)
    body_peak_hz  its centre (default 110 Hz)
    body_peak_q   its Q (default 1)
    loudness      the loudness compensation (reference level, speaker cutoff, ceiling, tracking)
    """

    bass: HybridBassSpec = field(default_factory=default_bass)
    body_peak_db: float = 4.0
    body_peak_hz: float = 110.0
    body_peak_q: float = 1.0
    loudness: LoudnessSpec = field(default_factory=LoudnessSpec)

    def __post_init__(self) -> None:
        if not isinstance(self.bass, HybridBassSpec):
            raise ValueError(f"bass must be a HybridBassSpec, got {type(self.bass).__name__}")
        if not isinstance(self.loudness, LoudnessSpec):
            raise ValueError(f"loudness must be a LoudnessSpec, got {type(self.loudness).__name__}")
        object.__setattr__(self, "body_peak_db", _real("body_peak_db", self.body_peak_db, 0.0, 12.0))
        object.__setattr__(self, "body_peak_hz", _real("body_peak_hz", self.body_peak_hz, 60.0, 250.0))
        object.__setattr__(self, "body_peak_q", _real("body_peak_q", self.body_peak_q, 0.3, 4.0))

    def to_dict(self) -> dict:
        return {"bass": self.bass.to_dict(), "body_peak_db": self.body_peak_db, "body_peak_hz": self.body_peak_hz,
                "body_peak_q": self.body_peak_q, "loudness": self.loudness.to_dict()}

    @classmethod
    def from_dict(cls, data: object) -> "BoomSoundSpec":
        if not isinstance(data, dict):
            raise ValueError(f"boomSound spec must be a JSON object, got {type(data).__name__}")
        unknown = set(data) - set(SPEC_FIELDS)
        if unknown:
            raise ValueError(f"unknown boomSound keys: {sorted(unknown)}")
        values = dict(data)
        if "bass" in values:
            values["bass"] = HybridBassSpec.from_dict(values["bass"])
        if "loudness" in values:
            values["loudness"] = LoudnessSpec.from_dict(values["loudness"])
        return cls(**values)


@dataclass(frozen=True)
class PipelineReport:
    spec: dict
    volume_db: float
    listening_phon: float
    compensation: dict
    bass: dict
    output_peak_dbfs: float | None
    output_true_peak_dbtp: float | None
    warnings: tuple[str, ...]

    def to_dict(self) -> dict:
        data = asdict(self)
        data["warnings"] = list(self.warnings)
        return data


@dataclass(frozen=True)
class Stems:
    dry: AudioBuffer          # the input through the dry path (+ body peak), time-aligned
    harmonics: AudioBuffer    # the hybrid's harmonics at the spec's gain, time-aligned
    report: HybridBassReport


def body_eq(spec: BoomSoundSpec) -> FilterChain | None:
    """The dry-path peaking EQ, or None when body_peak_db is 0."""
    if spec.body_peak_db == 0:
        return None
    return FilterChain([FilterSpec("peaking", spec.body_peak_hz, q=spec.body_peak_q, gain_db=spec.body_peak_db)],
                       name="kick body")


def _check(audio: object, spec: object) -> None:
    if not isinstance(audio, AudioBuffer):
        raise ValueError(f"audio must be an AudioBuffer, got {type(audio).__name__}")
    if not isinstance(spec, BoomSoundSpec):
        raise ValueError(f"spec must be a BoomSoundSpec, got {type(spec).__name__}")


def _warnings(out: AudioBuffer, comp: CompensationPlan) -> tuple[str, ...]:
    notes = []
    if out.peak > 0 and true_peak_dbtp(out) > 0:
        notes.append(f"output true peak {true_peak_dbtp(out):.2f} dBTP is above 0 dBTP: it will clip once written "
                     "to a fixed-point file; lower the input level or the volume")
    if comp.listening_phon < RELIABLE_PHON:
        notes.append(f"listening level {comp.listening_phon:g} phon is below {RELIABLE_PHON:g}: the compensation "
                     f"is held at its {RELIABLE_PHON:g}-phon value (ISO 226 is informative only there)")
    if comp.fit_error_db > 1.0:
        notes.append(f"compensation EQ is {comp.fit_error_db:.2f} dB off its target (the boost ceiling cuts the curve)")
    return tuple(notes)


def process(audio: AudioBuffer, spec: BoomSoundSpec | None = None,
            volume_db: float = 0.0) -> tuple[AudioBuffer, PipelineReport]:
    """The whole chain, offline: output time-aligned with the input, same length."""
    spec = BoomSoundSpec() if spec is None else spec
    _check(audio, spec)
    comp = plan(spec.loudness, volume_db, audio.sample_rate)
    processed, bass_report = hybrid_bass(audio, with_harmonics(spec.bass, comp), body_eq(spec))
    out = apply(processed, comp)
    peak = out.peak
    report = PipelineReport(
        spec=spec.to_dict(), volume_db=comp.volume_db, listening_phon=comp.listening_phon,
        compensation=comp.to_dict(), bass=bass_report.to_dict(),
        output_peak_dbfs=None if peak == 0 else round(float(lin_to_db(peak)), 2),
        output_true_peak_dbtp=None if peak == 0 else round(float(true_peak_dbtp(out)), 2),
        warnings=_warnings(out, comp),
    )
    return out, report


def stems(audio: AudioBuffer, spec: BoomSoundSpec | None = None) -> Stems:
    """The dry path and the harmonics apart (full volume). dry + harmonics == process(audio, spec)."""
    spec = BoomSoundSpec() if spec is None else spec
    _check(audio, spec)
    dry, harmonics, report = hybrid_parts(audio, spec.bass, body_eq(spec))
    return Stems(dry=dry, harmonics=harmonics, report=report)


def compensation_table(spec: BoomSoundSpec | None = None, sample_rate: int = 48000,
                       volumes: tuple[float, ...] = DEFAULT_VOLUMES) -> dict:
    """What a live player needs, per volume: master gain, two low shelves, harmonics gain.

    A player renders EQ(gain * (dry + harmonics_gain * harmonics)) with the row
    nearest its volume (mix_stems is the reference). The shelves are RBJ low
    shelves at Q = 1/sqrt(2), i.e. Web Audio BiquadFilterNode type "lowshelf"
    with `frequency` and `gain` as given (Web Audio ignores Q for this type).
    """
    spec = BoomSoundSpec() if spec is None else spec
    if not isinstance(spec, BoomSoundSpec):
        raise ValueError(f"spec must be a BoomSoundSpec, got {type(spec).__name__}")
    if not volumes:
        raise ValueError("volumes must not be empty")
    rows = []
    for v in volumes:
        comp = plan(spec.loudness, v, sample_rate)
        rows.append({
            "volume_db": comp.volume_db,
            "listening_phon": comp.listening_phon,
            "gain": float(10 ** (comp.volume_db / 20)),
            "harmonics_extra_db": comp.harmonics_extra_db,
            "harmonics_gain": float(10 ** (comp.harmonics_extra_db / 20)),
            "shelves": [{"type": "lowshelf", "frequency": f.freq, "gain_db": f.gain_db, "q": f.q}
                        for f in comp.eq.filters],
            "fit_error_db": comp.fit_error_db,
        })
    return {"sample_rate": int(sample_rate), "spec": spec.to_dict(),
            "render": "EQ(gain * (dry + harmonics_gain * harmonics)); shelves = Web Audio 'lowshelf'",
            "rows": rows}


def mix_stems(parts: Stems, row: dict) -> AudioBuffer:
    """Reference for a live player: one compensation_table row applied to the stems."""
    if not isinstance(parts, Stems):
        raise ValueError(f"parts must be Stems, got {type(parts).__name__}")
    try:
        gain, harmonics_gain = float(row["gain"]), float(row["harmonics_gain"])
        shelves = [FilterSpec("low_shelf", float(s["frequency"]), q=float(s["q"]), gain_db=float(s["gain_db"]))
                   for s in row["shelves"]]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"row is not a compensation_table row: {error}") from None
    fs = parts.dry.sample_rate
    summed = AudioBuffer._wrap(gain * (parts.dry.samples + harmonics_gain * parts.harmonics.samples), fs)
    return FilterChain(shelves, name="loudness compensation").apply(summed)