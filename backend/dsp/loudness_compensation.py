"""Loudness compensation for boomSound: deep bass at low volume.

The ear loses bass faster than mids as the level drops (equal-loudness
contours, ISO 226). Music mixed at a reference level (default 80 phon)
sounds thin when played 20-40 dB lower. This module computes, for a
playback volume, how much each frequency must rise to keep the mix's
balance, and turns it into:

1. an EQ above the speaker's cutoff: low-shelf biquads (default 2) fitted to
   the target, exportable like any FilterChain (e.g. to a miniDSP). Their Q
   is fixed at 1/sqrt(2), the slope of Web Audio's BiquadFilterNode
   "lowshelf" (which ignores Q), so a browser can play the same EQ with
   native nodes; fixing it costs < 0.05 dB of fit error;
2. extra virtual-bass harmonics for the part below the cutoff, which the
   speaker cannot play: boosting there only costs cone excursion.

Model
-----
Equal-loudness contours: ISO 226:2003, formula and 29-point tables (20 Hz -
12.5 kHz), interpolated in log frequency (PCHIP) between table points. The
2023 edition revised the contours slightly; this module uses the 2003
values. Contours are reliable from 20 to 90 phon; below 20 phon (very low
volume) they are informative only, so the compensation is held at its
20-phon value there (the listening level is still reported as is).

Calibration assumption: at volume_db = 0 the system plays the music at the
reference loudness (reference_phon, a 1 kHz tone at that many dB SPL), and
the volume control is a digital gain, so the listening level is
reference_phon + volume_db. Without a measurement of the room this is the
honest best guess; reference_phon is the knob that corrects it.

Compensation at frequency f (dB) = how much more SPL f needs, relative to
1 kHz, at the listening level than at the reference level:
    C(f) = [L(f, Ln) - Ln] - [L(f, Lr) - Lr],  Ln = Lr + volume_db
Measured (reference 80 phon): at -20 dB, +6.2 dB at 100 Hz and +8.8 at 40 Hz;
at -40 dB, +11.9 and +17.3. Above 1 kHz C stays within about +-3 dB, so the
target is bass only (0 above 1 kHz).

EQ target: C(f) for f >= speaker_cutoff_hz, held at C(cutoff) below it (no
extra boost where the speaker cannot play), and capped at
min(max_boost_db, -volume_db). The second cap is a headroom guarantee: the
volume gain plus the EQ never exceeds 0 dB, so the output is never louder
at any frequency than the input at full volume. Fit: least squares on the
dB response over 60 Hz - 2 kHz (weight 1) and 20-60 Hz (weight 0.3), from a
fixed starting point, so plans change smoothly with the volume (the shelf
frequencies stay put, the gains grow). Measured fit error: 0.1-0.4 dB down to
-40 dB; 1.2 dB at -60 dB, where the 15 dB ceiling cuts the curve.

Harmonics: the virtual bass fundamental sits near f0 = sqrt(bass_min * cutoff)
(40 Hz for 20-80 Hz). It would need C(f0); its harmonics, around 2.5 f0
(between the 2nd and 3rd, the strongest of the mixed timbre), already get the
EQ's boost there. harmonics_extra_db = max(0, C(f0) - EQ(2.5 f0)), scaled by
harmonics_tracking (0..1). This assumes the virtual pitch should grow as the
missing fundamental would; it is a design rule, not a measured law (the
loudness of a virtual pitch is not covered by ISO 226).
"""
from __future__ import annotations

import dataclasses
from dataclasses import asdict, dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

from .audio_engine import AudioBuffer
from .filters import FilterChain, FilterSpec, _integer, _real

# ISO 226:2003, Table 1: frequency, exponent alpha_f, transfer magnitude L_U, hearing threshold T_f.
ISO_FREQS = np.array([20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000,
                      1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500], dtype=float)
ISO_ALPHA = np.array([0.532, 0.506, 0.480, 0.455, 0.432, 0.409, 0.387, 0.367, 0.349, 0.330, 0.315, 0.301, 0.288,
                      0.276, 0.267, 0.259, 0.253, 0.250, 0.246, 0.244, 0.243, 0.243, 0.243, 0.242, 0.242, 0.245,
                      0.254, 0.271, 0.301])
ISO_LU = np.array([-31.6, -27.2, -23.0, -19.1, -15.9, -13.0, -10.3, -8.1, -6.2, -4.5, -3.1, -2.0, -1.1, -0.4, 0.0,
                   0.3, 0.5, 0.0, -2.7, -4.1, -1.0, 1.7, 2.5, 1.2, -2.1, -7.1, -11.2, -10.7, -3.1])
ISO_TF = np.array([78.5, 68.7, 59.5, 51.1, 44.0, 37.5, 31.5, 26.5, 22.1, 17.9, 14.4, 11.4, 8.6, 6.2, 4.4, 3.0, 2.2,
                   2.4, 3.5, 1.7, -1.3, -4.2, -6.0, -5.4, -1.5, 6.0, 12.6, 13.9, 12.3])
MIN_PHON, MAX_PHON = 0.0, 90.0
RELIABLE_PHON = 20.0              # below this ISO 226 is informative only: compensation is held
TARGET_UPPER_HZ = 1000.0          # bass only: no compensation above
FIT_FREQS = np.geomspace(20.0, 2000.0, 120)
FIT_FULL_WEIGHT_HZ = 60.0         # below this the fit counts 0.3
HARMONIC_RATIO = 2.5              # where the virtual bass harmonics sit, relative to f0
SHELF_Q = 1 / np.sqrt(2)          # fixed: Web Audio's lowshelf ignores Q and uses exactly this slope
SHELF_FREQ_RANGE = (25.0, 1500.0)
SPEC_FIELDS = ("reference_phon", "speaker_cutoff_hz", "bass_min_hz", "max_boost_db", "sections",
               "harmonics_tracking", "enabled")


def iso226_spl(freqs: np.ndarray | float, phon: float) -> np.ndarray:
    """SPL (dB) of a pure tone at each frequency that sounds as loud as `phon` (ISO 226:2003)."""
    phon = _real("phon", phon, MIN_PHON, MAX_PHON)
    f = np.atleast_1d(np.asarray(freqs, dtype=float))
    if not np.all(np.isfinite(f)) or np.any(f < ISO_FREQS[0]) or np.any(f > ISO_FREQS[-1]):
        raise ValueError(f"freqs must lie within {ISO_FREQS[0]:g} - {ISO_FREQS[-1]:g} Hz (ISO 226)")
    af = (4.47e-3 * (10 ** (0.025 * phon) - 1.15)
          + (0.4 * 10 ** ((ISO_TF + ISO_LU) / 10 - 9)) ** ISO_ALPHA)
    table = 10 / ISO_ALPHA * np.log10(af) - ISO_LU + 94
    return PchipInterpolator(np.log(ISO_FREQS), table)(np.log(f))


def compensation_db(freqs: np.ndarray | float, listening_phon: float, reference_phon: float) -> np.ndarray:
    """C(f): extra SPL each frequency needs, relative to 1 kHz, at the listening level vs the reference."""
    return ((iso226_spl(freqs, listening_phon) - listening_phon)
            - (iso226_spl(freqs, reference_phon) - reference_phon))


@dataclass(frozen=True)
class LoudnessSpec:
    """Parameters.

    reference_phon      loudness the music is meant for, reached at volume 0 dB (default 80)
    speaker_cutoff_hz   lowest frequency the speaker plays; below it the EQ
                        holds and the deficit goes to the harmonics (default 80)
    bass_min_hz         bottom of the virtual bass band, for f0 (default 20)
    max_boost_db        EQ boost ceiling (default 15)
    sections            low-shelf biquads in the EQ (default 2)
    harmonics_tracking  0..1, share of the below-cutoff deficit given to the
                        virtual bass harmonics (default 1)
    enabled             False: plans are flat (no EQ, no extra harmonics)
    """

    reference_phon: float = 80.0
    speaker_cutoff_hz: float = 80.0
    bass_min_hz: float = 20.0
    max_boost_db: float = 15.0
    sections: int = 2
    harmonics_tracking: float = 1.0
    enabled: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "reference_phon", _real("reference_phon", self.reference_phon, 40.0, MAX_PHON))
        object.__setattr__(self, "speaker_cutoff_hz",
                           _real("speaker_cutoff_hz", self.speaker_cutoff_hz, 25.0, 250.0))
        object.__setattr__(self, "bass_min_hz", _real("bass_min_hz", self.bass_min_hz, 20.0, 100.0))
        if self.bass_min_hz >= self.speaker_cutoff_hz:
            raise ValueError(f"bass_min_hz ({self.bass_min_hz}) must be below speaker_cutoff_hz "
                             f"({self.speaker_cutoff_hz})")
        object.__setattr__(self, "max_boost_db", _real("max_boost_db", self.max_boost_db, 0.0, 30.0))
        sections = _integer("sections", self.sections)
        if not 1 <= sections <= 4:
            raise ValueError(f"sections must be 1..4, got {sections}")
        object.__setattr__(self, "sections", sections)
        object.__setattr__(self, "harmonics_tracking",
                           _real("harmonics_tracking", self.harmonics_tracking, 0.0, 1.0))
        if not isinstance(self.enabled, (bool, np.bool_)):
            raise ValueError(f"enabled must be True or False, got {self.enabled!r}")
        object.__setattr__(self, "enabled", bool(self.enabled))

    @property
    def f0_hz(self) -> float:
        return float(np.sqrt(self.bass_min_hz * self.speaker_cutoff_hz))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: object) -> "LoudnessSpec":
        if not isinstance(data, dict):
            raise ValueError(f"loudness spec must be a JSON object, got {type(data).__name__}")
        unknown = set(data) - set(SPEC_FIELDS)
        if unknown:
            raise ValueError(f"unknown loudness keys: {sorted(unknown)}")
        return cls(**data)


@dataclass(frozen=True)
class CompensationPlan:
    spec: LoudnessSpec
    volume_db: float
    listening_phon: float
    eq: FilterChain
    harmonics_extra_db: float
    boost_ceiling_db: float          # min(max_boost_db, -volume_db)
    fit_error_db: float              # max |EQ - target| over 60 Hz - 2 kHz
    sample_rate: int

    def target_db(self, freqs: np.ndarray | float) -> np.ndarray:
        """The curve the EQ was fitted to (for plotting); 0 everywhere when the spec is disabled."""
        f = np.atleast_1d(np.asarray(freqs, dtype=float))
        if not self.spec.enabled:
            return np.zeros_like(f)
        return _target_curve(self.spec, self.listening_phon, self.boost_ceiling_db)(f)

    def to_dict(self) -> dict:
        return {"spec": self.spec.to_dict(), "volume_db": self.volume_db, "listening_phon": self.listening_phon, "eq": self.eq.to_dict(),
                "harmonics_extra_db": self.harmonics_extra_db, "boost_ceiling_db": self.boost_ceiling_db,
                "fit_error_db": self.fit_error_db, "sample_rate": self.sample_rate}


def _target_curve(spec: LoudnessSpec, listening_phon: float, ceiling: float):
    listening_phon = max(listening_phon, RELIABLE_PHON)

    def target(freqs: np.ndarray) -> np.ndarray:
        f = np.atleast_1d(freqs)
        held = np.clip(np.maximum(f, spec.speaker_cutoff_hz), ISO_FREQS[0], ISO_FREQS[-1])
        c = compensation_db(held, listening_phon, spec.reference_phon)
        c = np.where(f > TARGET_UPPER_HZ, 0.0, c)
        return np.clip(c, 0.0, ceiling)
    return target


def _shelves(params: np.ndarray) -> FilterChain:
    """params = [log f, gain dB] per shelf; Q fixed at SHELF_Q."""
    return FilterChain([
        FilterSpec("low_shelf", float(np.exp(params[2 * i])), q=SHELF_Q, gain_db=float(params[2 * i + 1]))
        for i in range(len(params) // 2)
    ], name="loudness compensation")


def _db(chain: FilterChain, freqs: np.ndarray, fs: int) -> np.ndarray:
    return 20 * np.log10(np.maximum(np.abs(chain.response(freqs, fs)), 1e-12))


def plan(spec: LoudnessSpec, volume_db: float, sample_rate: int = 48000) -> CompensationPlan:
    """Compensation EQ and extra harmonics for a playback volume (dB re the reference, <= 0)."""
    if not isinstance(spec, LoudnessSpec):
        raise ValueError(f"spec must be a LoudnessSpec, got {type(spec).__name__}")
    volume_db = _real("volume_db", volume_db, -spec.reference_phon, 0.0)
    fs = _integer("sample_rate", sample_rate)
    if fs < 2 * FIT_FREQS[-1] + 1:
        raise ValueError(f"sample_rate must exceed {2 * FIT_FREQS[-1]:g} Hz, got {fs}")
    listening = spec.reference_phon + volume_db
    ceiling = max(0.0, min(spec.max_boost_db, -volume_db))
    target = _target_curve(spec, listening, ceiling)
    t = target(FIT_FREQS)

    if not spec.enabled or np.max(t) <= 1e-6:
        eq, extra, error = FilterChain([], name="loudness compensation"), 0.0, 0.0
    else:
        n = spec.sections
        start, low, high = [], [], []
        for fc in np.geomspace(500.0, 120.0, n):   # fixed start: smooth plans across volumes
            start += [np.log(fc), float(t[0]) / n]
            low += [np.log(SHELF_FREQ_RANGE[0]), 0.0]
            high += [np.log(SHELF_FREQ_RANGE[1]), ceiling]
        start = np.clip(start, low, high)
        weight = np.where(FIT_FREQS >= FIT_FULL_WEIGHT_HZ, 1.0, 0.3)
        fit = least_squares(lambda p: weight * (_db(_shelves(p), FIT_FREQS, fs) - t), start, bounds=(low, high))
        eq = _shelves(fit.x)
        # Headroom guarantee: scale the gains down until the EQ stays under the ceiling.
        params = fit.x.reshape(-1, 2).copy()
        while (peak := eq.max_gain_db(fs)) > ceiling:
            params[:, 1] *= 0.999 * ceiling / peak
            eq = _shelves(params.ravel())
        full = FIT_FREQS >= FIT_FULL_WEIGHT_HZ
        error = float(np.max(np.abs(_db(eq, FIT_FREQS[full], fs) - t[full])))
        need = float(compensation_db(spec.f0_hz, max(listening, RELIABLE_PHON), spec.reference_phon)[0])
        have = float(_db(eq, np.array([HARMONIC_RATIO * spec.f0_hz]), fs)[0])
        extra = spec.harmonics_tracking * max(0.0, need - have)

    return CompensationPlan(spec=spec, volume_db=volume_db, listening_phon=listening, eq=eq,
                            harmonics_extra_db=round(extra, 3), boost_ceiling_db=ceiling,
                            fit_error_db=round(error, 3), sample_rate=fs)


def apply(audio: AudioBuffer, compensation: CompensationPlan) -> AudioBuffer:
    """Volume gain then compensation EQ: the output at the plan's volume."""
    if not isinstance(audio, AudioBuffer):
        raise ValueError(f"audio must be an AudioBuffer, got {type(audio).__name__}")
    if not isinstance(compensation, CompensationPlan):
        raise ValueError(f"compensation must be a CompensationPlan, got {type(compensation).__name__}")
    if audio.sample_rate != compensation.sample_rate:
        raise ValueError(f"plan made for {compensation.sample_rate} Hz, audio is {audio.sample_rate} Hz")
    scaled = AudioBuffer._wrap(audio.samples * 10 ** (compensation.volume_db / 20), audio.sample_rate)
    return compensation.eq.apply(scaled)


def with_harmonics(bass_spec, compensation: CompensationPlan):
    """The virtual bass spec (VirtualBassSpec, SpectralBassSpec or HybridBassSpec) with the plan's extra harmonics.

    harmonics_gain_db is raised by harmonics_extra_db, within the spec's own limit.
    """
    from .hybrid_bass import HybridBassSpec
    from .spectral_bass import SpectralBassSpec
    from .virtual_bass import MAX_HARMONICS_GAIN_DB, VirtualBassSpec

    if not isinstance(compensation, CompensationPlan):
        raise ValueError(f"compensation must be a CompensationPlan, got {type(compensation).__name__}")
    if isinstance(bass_spec, HybridBassSpec):
        return dataclasses.replace(bass_spec, spectral=with_harmonics(bass_spec.spectral, compensation))
    if not isinstance(bass_spec, (VirtualBassSpec, SpectralBassSpec)):
        raise ValueError(f"bass_spec must be a virtual, spectral or hybrid bass spec, got {type(bass_spec).__name__}")
    gain = min(bass_spec.harmonics_gain_db + compensation.harmonics_extra_db, MAX_HARMONICS_GAIN_DB)
    return dataclasses.replace(bass_spec, harmonics_gain_db=gain)