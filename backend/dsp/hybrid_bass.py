"""Hybrid virtual bass for boomSound: NLD on attacks, spectral everywhere else.

spectral_bass.py gives every note its own harmonics (low intermodulation)
but its STFT smears attacks; virtual_bass.py (NLD) is instant but mixes
simultaneous notes. The hybrid runs both on the same input and crossfades:

    harmonics = a * NLD + (1 - a) * spectral

a is 0 except on onsets: it rises with the onset (spectral_bass.onset_strength,
the detector of transient restoration: a 6-12 dB rise over the previous
150 ms, in the bass band, or with onset_detector="wide" also in the
cutoff..2x and 2x..4x bands), holds for attack_ms and fades back over
fade_ms. The fade is centred: the NLD begins to fade in fade_ms / 2 (15 ms)
before the onset is detected, and only reaches full weight on it. In stereo
(link_transients, default) one weight serves both channels. The two harmonic signals share filters, timbre (nld,
harmonic_balance, drive), calibration and alignment, so they sit on the same
time grid; the spectral side keeps its own settings (by default with
transient_restore=1, which also removes most of its pre-echo).

Measured (cutoff 80, band to 320 Hz, harmonics at 0 dB, kick alone; harmonics
level in dB relative to the 50 ms before the same hit, at 5/20/50/100/200 ms
after it: relative levels, not absolute ones):

    NLD                          21   22   25   21   16
    spectral, transient_restore  18   21   23   19   18
    hybrid (60 ms, fade 30 ms)   24   24   28   16   16

Kick over a held 45 Hz note (0.3), same columns:

    NLD                           0.3  4.6  6.0 -0.4 -0.9
    hybrid, "bass" detector      -1.7 -0.7 -1.7 -3.2 -1.0   (= spectral: hit not found)
    hybrid, "wide" detector       1.2  5.5  1.4 -1.2 -3.0

The hybrid starts harder than either (the spectral pre-echo is gone, the NLD
attack is louder: on this kick the NLD's harmonics are ~5 dB above the
spectral's) and decays like the NLD. Held notes: two equal tones -49 dB, as
spectral (the NLD never enters). Limits:
* During the attack window two simultaneous notes intermodulate as with the
  NLD; with "bass" detection a kick over a loud held note is not found, so
  nothing changes there (use onset_detector="wide").
* The two sides are not phase-identical on a sweeping kick, so the fade can
  dip a little (about 2 dB below spectral alone, 80-150 ms after the hit).

Offline only, like spectral_bass. enabled=False is an exact bypass.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .audio_engine import AudioBuffer
from .filters import FilterChain, _real
from .levels import lin_to_db, true_peak_dbtp
from .spectral_bass import (
    SpectralBassSpec, _columns, _envelope, _harmonics, _past_max, _smooth, onset_bands, onset_strength,
)
from .virtual_bass import dry_path, generate_harmonics as nld_harmonics, path_offset_samples

MIN_ATTACK_MS, MAX_ATTACK_MS = 10.0, 300.0
MIN_FADE_MS, MAX_FADE_MS = 2.0, 150.0
SPEC_FIELDS = ("spectral", "attack_ms", "fade_ms")


def _default_spectral() -> SpectralBassSpec:
    return SpectralBassSpec(transient_restore=1.0)


@dataclass(frozen=True)
class HybridBassSpec:
    """Parameters.

    spectral   the spectral side (and every shared setting: cutoff, timbre,
               gain, dry path, onset detector); default transient_restore=1
    attack_ms  how long the NLD holds after an onset (default 60 ms)
    fade_ms    crossfade length back to spectral (default 30 ms)
    """

    spectral: SpectralBassSpec = field(default_factory=_default_spectral)
    attack_ms: float = 60.0
    fade_ms: float = 30.0

    def __post_init__(self) -> None:
        if not isinstance(self.spectral, SpectralBassSpec):
            raise ValueError(f"spectral must be a SpectralBassSpec, got {type(self.spectral).__name__}")
        object.__setattr__(self, "attack_ms", _real("attack_ms", self.attack_ms, MIN_ATTACK_MS, MAX_ATTACK_MS))
        object.__setattr__(self, "fade_ms", _real("fade_ms", self.fade_ms, MIN_FADE_MS, MAX_FADE_MS))

    @property
    def enabled(self) -> bool:
        return self.spectral.enabled

    def to_dict(self) -> dict:
        return {"spectral": self.spectral.to_dict(), "attack_ms": self.attack_ms, "fade_ms": self.fade_ms}

    @classmethod
    def from_dict(cls, data: object) -> "HybridBassSpec":
        if not isinstance(data, dict):
            raise ValueError(f"hybrid bass spec must be a JSON object, got {type(data).__name__}")
        unknown = set(data) - set(SPEC_FIELDS)
        if unknown:
            raise ValueError(f"unknown hybrid bass keys: {sorted(unknown)}")
        values = dict(data)
        if "spectral" in values:
            values["spectral"] = SpectralBassSpec.from_dict(values["spectral"])
        return cls(**values)


@dataclass(frozen=True)
class HybridBassReport:
    spec: dict
    bypassed: bool
    sample_rate: int
    input_frames: int
    output_frames: int
    path_offset_samples: int
    added_latency_samples: int
    harmonics_rms_dbfs: float | None
    nld_fraction: float | None        # share of channel-samples where the NLD has any weight
    output_true_peak_dbtp: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def attack_weight(source: np.ndarray, fs: int, attack_ms: float, fade_ms: float,
                  context: tuple[np.ndarray, ...] = ()) -> np.ndarray:
    """0..1 per sample: the NLD's share. Rises with an onset, holds attack_ms, fades over fade_ms.

    Onsets as spectral_bass.onset_strength (same thresholds and shared floor),
    without the restoration mask's long pre/post extension. source is the
    bass band, 1-D or 2-D (samples x channels: one linked weight). The fade is
    a centred moving average, so the NLD starts fading in fade_ms / 2 before
    the onset is detected and is fully out fade_ms / 2 after the hold.
    """
    onset = onset_strength([_envelope(x, fs) for x in (*_columns(source), *context)], fs)
    held = np.maximum(onset, _past_max(onset, int(fs * attack_ms / 1000)))
    return np.clip(_smooth(held, fs * fade_ms / 1000), 0.0, 1.0)


def _check_inputs(audio: object, spec: object) -> int:
    """Types only: the sample rate is checked after the bypass, so a disabled spec passes at any rate."""
    if not isinstance(audio, AudioBuffer):
        raise ValueError(f"audio must be an AudioBuffer, got {type(audio).__name__}")
    if not isinstance(spec, HybridBassSpec):
        raise ValueError(f"spec must be a HybridBassSpec, got {type(spec).__name__}")
    return audio.sample_rate


def _mix(audio: AudioBuffer, spec: HybridBassSpec, valid: int) -> tuple[np.ndarray, int]:
    """Hybrid harmonics (causal timing) and the number of valid channel-samples with NLD weight."""
    fs, sspec = audio.sample_rate, spec.spectral
    spectral = _harmonics(audio, sspec, valid_frames=valid)
    nld = nld_harmonics(audio, sspec.as_virtual_bass())[1].samples
    def context(c: int) -> tuple[np.ndarray, ...]:
        return onset_bands(audio.samples[:, c], fs, sspec.cutoff_hz) if sspec.onset_detector == "wide" else ()

    if sspec.link_transients and audio.channels > 1:   # one weight for all channels: the image stays put
        linked = tuple(band for c in range(audio.channels) for band in context(c))
        weights = [attack_weight(spectral.bass.samples, fs, spec.attack_ms, spec.fade_ms, linked)] * audio.channels
    else:
        weights = [attack_weight(spectral.bass.samples[:, c], fs, spec.attack_ms, spec.fade_ms, context(c))
                   for c in range(audio.channels)]
    out = np.empty_like(nld)
    for c, a in enumerate(weights):
        out[:, c] = a * nld[:, c] + (1 - a) * spectral.harmonics.samples[:, c]
    return out, sum(int(np.count_nonzero(a[:valid] > 0)) for a in weights)


def generate_harmonics(audio: AudioBuffer, spec: HybridBassSpec) -> AudioBuffer:
    """Hybrid harmonics, causal timing (as virtual_bass / spectral_bass). Disabled: silence."""
    _check_inputs(audio, spec)
    if not spec.enabled:
        return AudioBuffer._wrap(np.zeros_like(audio.samples), audio.sample_rate)
    spec.spectral.check_rate(audio.sample_rate)
    if audio.frames == 0:
        return AudioBuffer._wrap(np.zeros_like(audio.samples), audio.sample_rate)
    return AudioBuffer._wrap(_mix(audio, spec, audio.frames)[0], audio.sample_rate)


def hybrid_parts(
    audio: AudioBuffer, spec: HybridBassSpec, boost: FilterChain | None = None
) -> tuple[AudioBuffer, AudioBuffer, HybridBassReport]:
    """(dry path, harmonics, report): the two signals hybrid_bass adds, time-aligned with the input.

    hybrid_bass's output is exactly dry.samples + harmonics.samples. Kept apart they let a player
    change the harmonics' level live (e.g. loudness compensation in a browser) without reprocessing.
    Disabled spec: dry = the input itself, harmonics = silence.
    """
    fs = _check_inputs(audio, spec)
    if boost is not None and not isinstance(boost, FilterChain):
        raise ValueError(f"boost must be a FilterChain or None, got {type(boost).__name__}")
    vb = spec.spectral.as_virtual_bass()
    n, ch = audio.frames, audio.channels
    silence = AudioBuffer._wrap(np.zeros_like(audio.samples), fs)

    def report(out: AudioBuffer, bypassed: bool, shift: int = 0, harm_rms: float = 0.0,
               fraction: float | None = None) -> HybridBassReport:
        return HybridBassReport(
            spec=spec.to_dict(), bypassed=bypassed, sample_rate=fs, input_frames=n, output_frames=out.frames,
            path_offset_samples=shift, added_latency_samples=0,
            harmonics_rms_dbfs=None if harm_rms <= 0 else round(float(lin_to_db(harm_rms)), 2),
            nld_fraction=fraction,
            output_true_peak_dbtp=None if bypassed or out.peak == 0 else round(float(true_peak_dbtp(out)), 2),
        )

    if not spec.enabled:  # exact bypass, before any computation (and at any sample rate)
        return audio, silence, report(audio, True)
    spec.spectral.check_rate(fs)
    shift = path_offset_samples(vb, fs, boost)
    if n == 0:
        return audio, silence, report(audio, False, shift)

    padded = AudioBuffer._wrap(np.vstack([audio.samples, np.zeros((shift, ch))]), fs)
    mixed, weighted = _mix(padded, spec, n)
    dry = dry_path(audio, vb)
    if boost is not None:
        dry = boost.apply(dry)
    harmonics = mixed[shift: shift + n]
    out = AudioBuffer._wrap(dry.samples + harmonics, fs)
    return dry, AudioBuffer._wrap(harmonics, fs), report(out, False, shift, float(np.sqrt(np.mean(harmonics ** 2))),
                                                         round(weighted / (n * ch), 4))


def hybrid_bass(
    audio: AudioBuffer, spec: HybridBassSpec, boost: FilterChain | None = None
) -> tuple[AudioBuffer, HybridBassReport]:
    """Process audio (offline, output time-aligned with the input) and return (output, report)."""
    dry, harmonics, rep = hybrid_parts(audio, spec, boost)
    if rep.bypassed or audio.frames == 0:
        return audio, rep
    return AudioBuffer._wrap(dry.samples + harmonics.samples, audio.sample_rate), rep