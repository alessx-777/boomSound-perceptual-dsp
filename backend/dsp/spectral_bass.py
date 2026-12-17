"""Spectral virtual bass for boomSound: harmonics built per component.

Second variant of the virtual bass, written to remove intermodulation.
virtual_bass.py applies a nonlinearity to the whole bass band, so two
simultaneous notes produce sum and difference products (measured: with two
equal tones almost all generated energy is intermodulation). Here the bass
band is taken apart into its components first, and each component gets
only its own harmonics.

Signal flow (offline):

    input ─┬─ high-pass LR4 @ cutoff ─────────────────────── [boost] ── dry ──┐
           │                                                                 + ── out
           └─ low-pass LR4 @ cutoff ─ high-pass @ bass_min ─ STFT ─ peaks ─ harmonic synthesis ─ band-pass ─ gain ┘

Per STFT frame (Hann, fft_size samples, hop fft_size / 4, zero-phase so
phases refer to the frame centre):

1. Peaks: local maxima whose refined frequency lies between bass_min_hz and
   cutoff_hz (the search starts one bin outside the band on each side, so a
   note at 20.2 Hz whose peak sits in the bin below 20 Hz is not lost), above
   peak_threshold_db relative to the strongest peak of the frame (default
   -30 dB: Hann sidelobes sit at -31 dB, so lower thresholds would turn
   sidelobes into fake notes) and above the activity floor.
2. Frequency from phase (phase vocoder): the phase advance of the peak bin
   between consecutive frames gives the instantaneous frequency far more
   precisely than the bin spacing. Used only when the previous frame had a
   peak within one bin and no more than 20 dB weaker (otherwise its phase
   says nothing about this note, e.g. at an onset), and only when the
   result stays within one bin; otherwise parabolic interpolation.
3. Amplitude: peak magnitude corrected by the window's response at the
   measured offset from the bin centre.
4. Harmonics k = 2..: a component a cos(psi) contributes
   a * 2|C_k| cos(k (psi + pi/2) + arg C_k), where C_k are the Fourier
   coefficients of the virtual_bass NLD (nld, harmonic_balance, drive) on a
   unit sine. Same timbre and same calibration as virtual_bass, so a
   comparison between the two variants measures the method, not the sound
   design. Multiplying the phase by k locks every harmonic to its
   fundamental.
5. Overlap-add with the same Hann window (sums to 2 at hop N/4).

Measured (cutoff 80 Hz, band to 320 Hz, mixed timbre). Reproduce with
experiments/imd_study.py and experiments/kick_transient.py. Share of harmonic energy off the
input tones' harmonic series, analysed clear of the signal's ends:

                                  NLD      spectral 8192   spectral 16384
    single tone 47.3 Hz           -96*     -88              -100
    two equal tones, median*     -0.2      -34.9            -62.3
    40 Hz + 54 Hz (14 Hz apart)   -0.3      -31.0            -39.4
    40 Hz + 46 Hz (6 Hz apart)    -0.2      -1.2             -12.2
    kick: attack to 50 %          0 ms      33 ms            19 ms
    kick: time to peak            55 ms     73 ms            130 ms
    (* median over 8 intervals from a semitone to a major sixth above 35 Hz;
     NLD single tone measured in the same window.)

* Separation. Two components need about 14 Hz between them at 8192
  (about 8-10 Hz at 16384) to get their own harmonics; closer ones merge
  into one peak whose harmonics beat. A semitone at 35 Hz (2 Hz) never
  separates. Residual coupling between separated peaks comes from the Hann
  sidelobes (-31 dB at 2.5 bins), the main limit above that distance.
* Transients. The window smears attacks: on a kick the harmonics reach
  half level 19-33 ms after the hit (NLD: at once), and a longer FFT
  separates notes better but peaks later (73 vs 130 ms). A hybrid (NLD on transients,
  spectral on sustained notes) is the remedy this measurement calls for.
* Transient restoration (transient_restore, 0..1, default 0 = off). On
  onsets only, the harmonics take the attack of the bass band: gain =
  (source fast / slow envelope) / (harmonics fast / slow envelope), clamped
  to -60..+12 dB and raised to transient_restore; "fast" is a 3 ms Hilbert
  envelope, "slow" an fft_size average. An onset is where an envelope rises
  6 to 12 dB (smoothstep) above its own maximum over the previous 150 ms,
  excluding the last 10 ms. The mask covers fft_size / 2 before the onset
  (pre-echo) to 1.5 fft_size after it (smearing); outside it the gain is
  exactly 1, so steady notes keep spectral's low intermodulation. In
  stereo (link_transients, default) one mask and one gain, from the louder
  channel at each instant, serve both channels, like a linked compressor: a
  hit on one side lifts the other side's harmonics too (kick on the left,
  note on both: right side +10 dB on the hits, against +3 dB unlinked), so
  the L/R balance of the harmonics does not move. Centred material (L = R)
  is identical either way. The levels below are relative (dB against the
  same signal before the hit, or against the series lines), not absolute.
  Measured (8192, strength 1, defaults):
                                  spectral   + restore   NLD
    kick: attack to 50 %          33 ms      1.9 ms      0 ms
    kick: time to peak            73 ms      56 ms       55 ms
    kick: energy before the hit   -18 dB     -24 dB      -19 dB
    two equal held tones          -49 dB     -49 dB      -0.2 dB
  (16384: attack 19 -> 1.4 ms, peak 130 -> 57 ms.)

  Options for a kick over a held bass note, which the default misses (the
  bass band hardly rises; measured with a 45 Hz note at 0.3 under the kick,
  harmonics in dB relative to before the hit, at 5/20/50/100/200 ms):
    NLD                                     0.3   4.6   6.0  -0.4  -0.9
    spectral, restore (default "bass")     -1.7  -0.7  -1.7  -3.2  -1.0
    onset_detector="wide"                   0.0   0.3   3.5   0.9  -1.1
    "wide" + beat_guard_ms=100              2.6   3.5   3.8   1.3   0.5
  "wide" also looks in the input's cutoff..2x and 2x..4x bands, where the
  kick's body sticks out; hi-hats never trigger it. With a kick on every
  beat the mask is then on most of the time, and two held notes copy their
  beating onto the harmonics (held 35 + 52.5 Hz plus a hit every 0.5 s:
  spectral -28 dB, "wide" -10 dB, NLD -1.5 dB). beat_guard_ms puts a peak
  follower on the bass band's envelope, which fills the beating troughs
  (-13 dB). The follower is never put on the harmonics' envelope: tried,
  it held the harmonics up after the hit and the kick went soft and flat
  (heard and measured: +20 dB at 200 ms against the NLD's +16).
* Offline only. A real-time version would add at least fft_size of latency.
* Resolution is checked inside the band actually analysed (bass_min_hz to
  cutoff_hz): at least MIN_BAND_BINS bins, or the spec is refused for that
  sample rate.
* enabled=False is an exact bypass, checked first, as in virtual_bass.
* Report statistics count only frames centred on the real input, not on
  the zero padding at either end.

Filters, alignment and the dry path are shared with virtual_bass.py.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Literal

import numpy as np
from scipy.fft import next_fast_len
from scipy.ndimage import maximum_filter1d
from scipy.signal import butter, hilbert, sosfiltfilt

from .audio_engine import AudioBuffer
from .filters import FilterChain, _integer, _real
from .levels import lin_to_db, true_peak_dbtp
from .virtual_bass import ACTIVITY_KNEE_DB, VirtualBassSpec, _chains, _shape, dry_path, path_offset_samples

MIN_BAND_BINS = 4              # bins between bass_min_hz and cutoff_hz
PREVIOUS_PEAK_RANGE_DB = 20.0  # previous-frame peak must be within this of the current one

FFT_SIZES = (2048, 4096, 8192, 16384, 32768)
MAX_HARMONIC = 16
MIN_PEAK_THRESHOLD_DB, MAX_PEAK_THRESHOLD_DB = -60.0, -6.0

# Transient restoration (see module docstring).
TR_FAST_MS = 3.0          # fast envelope smoothing
TR_PAST_MS = 150.0        # onset: compared with the maximum over this past window ...
TR_GAP_MS = 10.0          # ... excluding the most recent TR_GAP_MS
TR_ONSET_DB = (6.0, 12.0)  # rise above that maximum: smoothstep from 0 to 1
TR_GAIN_DB = (-60.0, 12.0)  # gain clamp
TR_FLOOR_DB = -50.0       # envelopes below this, relative to the loudest, count as silence for onsets
TR_GAIN_SMOOTH_MS = 2.0
TR_MASK_SMOOTH_MS = 5.0
SPEC_FIELDS = (
    "cutoff_hz", "nld", "harmonic_balance", "drive", "harmonics_gain_db", "upper_hz", "bass_min_hz",
    "highpass_dry", "alignment", "alignment_f0_hz", "fft_size", "peak_threshold_db",
    "activity_floor_dbfs", "enabled", "dry_bass_db", "transient_restore", "onset_detector", "beat_guard_ms",
    "link_transients",
)
MAX_BEAT_GUARD_MS = 300.0
ONSET_DETECTORS = ("bass", "wide")


@dataclass(frozen=True)
class SpectralBassSpec:
    """Parameters. Shared names mean the same as in VirtualBassSpec.

    fft_size           STFT length in samples (default 8192: 170 ms at 48 kHz)
    peak_threshold_db  peaks weaker than this, relative to the frame's
                       strongest, are ignored (default -30 dB)
    transient_restore  0..1: how much of the bass band's attack envelope is
                       given back to the harmonics on onsets (default 0, off)
    onset_detector     where onsets are looked for: "bass" (default) the bass
                       band only; "wide" also the input's cutoff..2x and
                       2x..4x cutoff bands, so a kick is found over a held
                       bass note
    beat_guard_ms      0 (default, off) or the release in ms of a peak
                       follower on the bass band's envelope, which keeps two
                       held notes' beating off the harmonics during onsets
    link_transients    stereo: one onset mask and one restoration gain for all
                       channels (default True), so a hit louder on one side
                       does not move the image; False: each channel alone
    """

    cutoff_hz: float = 80.0
    nld: Literal["full_wave", "arctan", "mixed"] = "mixed"
    harmonic_balance: float = 0.5
    drive: float = 4.0
    harmonics_gain_db: float = -6.0
    upper_hz: float | None = None
    bass_min_hz: float = 20.0
    highpass_dry: bool = True
    alignment: Literal["reference", "none"] = "reference"
    alignment_f0_hz: float | None = None
    fft_size: int = 8192
    peak_threshold_db: float = -30.0
    activity_floor_dbfs: float = -80.0
    enabled: bool = True
    dry_bass_db: float | None = None
    transient_restore: float = 0.0
    onset_detector: Literal["bass", "wide"] = "bass"
    beat_guard_ms: float = 0.0
    link_transients: bool = True

    def __post_init__(self) -> None:
        # Shared parameters are validated (and normalised) by VirtualBassSpec.
        shared = self.as_virtual_bass()
        for name in ("cutoff_hz", "nld", "harmonic_balance", "drive", "harmonics_gain_db", "upper_hz",
                     "bass_min_hz", "highpass_dry", "alignment", "alignment_f0_hz", "activity_floor_dbfs",
                     "enabled", "dry_bass_db"):
            object.__setattr__(self, name, getattr(shared, name))
        size = _integer("fft_size", self.fft_size)
        if size not in FFT_SIZES:
            raise ValueError(f"fft_size must be one of {FFT_SIZES}, got {size}")
        object.__setattr__(self, "fft_size", size)
        object.__setattr__(self, "peak_threshold_db", _real(
            "peak_threshold_db", self.peak_threshold_db, MIN_PEAK_THRESHOLD_DB, MAX_PEAK_THRESHOLD_DB))
        object.__setattr__(self, "transient_restore", _real(
            "transient_restore", self.transient_restore, 0.0, 1.0))
        if not isinstance(self.onset_detector, str) or self.onset_detector not in ONSET_DETECTORS:
            raise ValueError(f"onset_detector must be one of {ONSET_DETECTORS}, got {self.onset_detector!r}")
        object.__setattr__(self, "beat_guard_ms", _real("beat_guard_ms", self.beat_guard_ms, 0.0, MAX_BEAT_GUARD_MS))
        if not isinstance(self.link_transients, (bool, np.bool_)):
            raise ValueError(f"link_transients must be True or False, got {self.link_transients!r}")
        object.__setattr__(self, "link_transients", bool(self.link_transients))

    def as_virtual_bass(self) -> VirtualBassSpec:
        """The equivalent NLD spec: same filters, alignment and timbre."""
        return VirtualBassSpec(
            cutoff_hz=self.cutoff_hz, nld=self.nld, harmonic_balance=self.harmonic_balance,
            drive=self.drive, harmonics_gain_db=self.harmonics_gain_db, upper_hz=self.upper_hz,
            bass_min_hz=self.bass_min_hz, highpass_dry=self.highpass_dry, alignment=self.alignment,
            alignment_f0_hz=self.alignment_f0_hz, latency_mode="offline",
            activity_floor_dbfs=self.activity_floor_dbfs, enabled=self.enabled,
            dry_bass_db=self.dry_bass_db,
        )

    def check_rate(self, sample_rate: int) -> int:
        fs = self.as_virtual_bass().check_rate(sample_rate)
        band_bins = (self.cutoff_hz - self.bass_min_hz) * self.fft_size / fs
        if band_bins < MIN_BAND_BINS:
            raise ValueError(
                f"fft_size {self.fft_size} at {fs} Hz gives only {band_bins:.1f} bins between "
                f"{self.bass_min_hz} and {self.cutoff_hz} Hz (need {MIN_BAND_BINS}); use a larger fft_size"
            )
        return fs

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: object) -> "SpectralBassSpec":
        if not isinstance(data, dict):
            raise ValueError(f"spectral bass spec must be a JSON object, got {type(data).__name__}")
        unknown = set(data) - set(SPEC_FIELDS)
        if unknown:
            raise ValueError(f"unknown spectral bass keys: {sorted(unknown)}")
        return cls(**data)


@dataclass(frozen=True)
class SpectralBassReport:
    spec: dict
    bypassed: bool
    sample_rate: int
    input_frames: int
    output_frames: int
    path_offset_samples: int
    added_latency_samples: int
    bass_band_rms_dbfs: float | None
    harmonics_rms_dbfs: float | None
    mean_peaks_per_frame: float | None   # components tracked per frame, averaged over channel-frames
    active_fraction: float | None        # share of channel-frames with at least one peak
    transient_fraction: float | None     # share of channel-samples inside an onset mask (None: restore off)
    output_true_peak_dbtp: float | None

    def to_dict(self) -> dict:
        return asdict(self)


# --- timbre: harmonic amplitudes and phases of the NLD -------------------------------

@lru_cache(maxsize=64)
def _harmonic_table(nld: str, balance: float, drive: float) -> tuple[np.ndarray, np.ndarray]:
    """(2|C_k|, arg C_k) for k = 0..MAX_HARMONIC of the calibrated NLD on sin(theta)."""
    vb = VirtualBassSpec(nld=nld, harmonic_balance=balance, drive=drive)
    n = 1 << 14
    c = np.fft.rfft(_shape(np.sin(2 * np.pi * np.arange(n) / n), vb)) / n
    return 2 * np.abs(c[: MAX_HARMONIC + 1]), np.angle(c[: MAX_HARMONIC + 1])


# --- STFT helpers -------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _window(size: int) -> np.ndarray:
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(size) / size)   # periodic Hann


def _dirichlet(delta: np.ndarray, size: int) -> np.ndarray:
    """sum over m = -N/2 .. N/2-1 of exp(-j 2 pi delta m / N), closed form (geometric series)."""
    delta = np.asarray(delta, dtype=float)
    r = np.exp(-2j * np.pi * delta / size)
    near_integer = np.abs(np.sin(np.pi * delta / size)) < 1e-12
    num = r ** (-size / 2) * (1 - r ** size)
    den = np.where(near_integer, 1.0, 1 - r)
    return np.where(near_integer, size * np.exp(1j * np.pi * delta), num / den)


def window_response(delta: np.ndarray | float, size: int) -> np.ndarray:
    """|W(delta)| of the centred periodic Hann at fractional bin offset delta, exact.

    Hann = 0.5 + 0.5 cos(2 pi m / N), so W(d) = 0.5 D(d) + 0.25 D(d - 1) + 0.25 D(d + 1)
    with D the Dirichlet sum. No table, no memory that grows with fft_size.
    """
    d = np.asarray(delta, dtype=float)
    return np.abs(0.5 * _dirichlet(d, size) + 0.25 * _dirichlet(d - 1, size) + 0.25 * _dirichlet(d + 1, size))


def _princarg(phase: np.ndarray) -> np.ndarray:
    return (phase + np.pi) % (2 * np.pi) - np.pi


def _bin_offset(k: int, mag: np.ndarray, phase: np.ndarray, prev: tuple | None, hop: int, size: int) -> tuple[float, bool]:
    """Fractional bin offset of the peak at bin k, and whether it came from the phase vocoder.

    prev = (prev_mag, prev_phase, prev_peaks) of the previous frame, or None.
    The phase advance is trusted only if the previous frame had a peak within
    one bin of k, no more than PREVIOUS_PEAK_RANGE_DB weaker, and the result
    stays within one bin; otherwise parabolic interpolation on log magnitude.
    """
    if prev is not None:
        prev_mag, prev_phase, prev_peaks = prev
        reliable = (len(prev_peaks) > 0 and np.min(np.abs(np.asarray(prev_peaks) - k)) <= 1
                    and prev_mag[k] >= mag[k] * 10 ** (-PREVIOUS_PEAK_RANGE_DB / 20))
        if reliable:
            advance = _princarg(phase[k] - prev_phase[k] - 2 * np.pi * k * hop / size)
            delta = advance * size / (2 * np.pi * hop)
            if abs(delta) <= 1.0:
                return float(delta), True
    a, b, c = (np.log(mag[k - 1] + 1e-300), np.log(mag[k] + 1e-300), np.log(mag[k + 1] + 1e-300))
    denom = a - 2 * b + c
    return (0.0 if denom == 0 else float(np.clip(0.5 * (a - c) / denom, -0.5, 0.5))), False


def _synthesise_channel(x: np.ndarray, spec: SpectralBassSpec, fs: int,
                        valid: int) -> tuple[np.ndarray, int, int, int]:
    """Harmonics for one channel.

    Returns (signal, frames, peaks used, frames with peaks); the counts cover
    only frames centred on the first `valid` samples (the real input).
    """
    size, hop = spec.fft_size, spec.fft_size // 4
    w = _window(size)
    amp2, phase_k = _harmonic_table(spec.nld, spec.harmonic_balance, spec.drive)
    upper = spec.as_virtual_bass().band_upper_hz
    padded = np.concatenate([np.zeros(size), x, np.zeros(size)])
    out = np.zeros_like(padded)
    df = fs / size
    # Search one bin beyond the band on each side; the refined frequency decides.
    k_lo = max(1, int(np.floor(spec.bass_min_hz / df)) - 1)
    k_hi = min(size // 2 - 1, int(np.ceil(spec.cutoff_hz / df)) + 1)
    floor_lo = spec.activity_floor_dbfs - ACTIVITY_KNEE_DB
    tau = (np.arange(size) - size // 2) / fs
    prev_phase = prev_mag = None
    prev_peaks = np.array([], dtype=int)
    frames = peaks_total = frames_with_peaks = 0

    for start in range(0, padded.size - size + 1, hop):
        centre = start + size // 2 - size          # in input samples
        counted = 0 <= centre < valid
        frames += counted
        spectrum = np.fft.rfft(np.roll(padded[start: start + size] * w, -size // 2))
        mag, phase = np.abs(spectrum), np.angle(spectrum)
        ks = np.arange(k_lo, k_hi + 1)
        is_peak = (mag[ks] > mag[ks - 1]) & (mag[ks] >= mag[ks + 1])
        bins = ks[is_peak]
        if bins.size:
            strongest = mag[bins].max()
            bins = bins[mag[bins] >= strongest * 10 ** (spec.peak_threshold_db / 20)]
        frame = np.zeros(size)
        used = 0
        prev = None if prev_phase is None else (prev_mag, prev_phase, prev_peaks)
        for k in bins:
            delta, _ = _bin_offset(int(k), mag, phase, prev, hop, size)
            f = (k + delta) * df
            if not spec.bass_min_hz <= f <= spec.cutoff_hz:
                continue
            amplitude = float(2 * mag[k] / window_response(delta, size))
            level_db = 20 * np.log10(max(amplitude, 1e-300))
            t = np.clip((level_db - floor_lo) / ACTIVITY_KNEE_DB, 0.0, 1.0)
            weight = t * t * (3 - 2 * t)
            if weight == 0:
                continue
            used += 1
            theta = phase[k] + np.pi / 2 + 2 * np.pi * f * tau   # input = sin(theta)
            for h in range(2, MAX_HARMONIC + 1):
                if h * f > 1.25 * upper or h * f >= 0.45 * fs:
                    break
                frame += weight * amplitude * amp2[h] * np.cos(h * theta + phase_k[h])
        if used:
            out[start: start + size] += w * frame
            if counted:
                frames_with_peaks += 1
                peaks_total += used
        prev_phase, prev_mag, prev_peaks = phase, mag, bins
    # Periodic Hann at hop N/4 overlap-adds to 2.
    return out[size: size + x.size] / 2.0, frames, peaks_total, frames_with_peaks


# --- transient restoration ---------------------------------------------------------------

def _smooth(e: np.ndarray, n: float) -> np.ndarray:
    """Centred moving average over n samples (shorter at the ends)."""
    n = max(1, int(round(n)))
    c = np.concatenate([[0.0], np.cumsum(e)])
    idx = np.arange(e.size)
    lo = np.clip(idx - n // 2, 0, e.size)
    hi = np.clip(idx + n - n // 2, 0, e.size)
    return (c[hi] - c[lo]) / (hi - lo)


def _past_max(e: np.ndarray, width: int, gap: int = 0) -> np.ndarray:
    """max(e[n-width : n-gap]) for every n (0 where that range is empty)."""
    span = width - gap
    if span <= 0:
        return np.zeros_like(e)
    padded = np.concatenate([np.zeros(width), e])
    c = maximum_filter1d(padded, span, mode="constant", cval=0.0)   # c[j] = max padded[j - span//2 : j - span//2 + span]
    return c[span // 2: span // 2 + e.size]


def _future_max(e: np.ndarray, width: int) -> np.ndarray:
    """max(e[n+1 : n+width+1]) for every n (0 where that range is empty)."""
    padded = np.concatenate([e, np.zeros(width + 1)])
    c = maximum_filter1d(padded, width, mode="constant", cval=0.0)
    return c[width // 2 + 1: width // 2 + 1 + e.size]


def _follow(e: np.ndarray, fs: int, release_ms: float) -> np.ndarray:
    """Peak follower: instant attack, exponential release; exact, no loop.

    f(n) = max over m <= n of e(m) exp(-(n - m) / tau), computed in the log
    domain as a running maximum of log e(m) + m / tau.
    """
    tau = fs * release_ms / 1000
    m = np.arange(e.size) / tau
    log_e = np.log(np.maximum(e, 1e-300))
    return np.exp(np.maximum.accumulate(log_e + m) - m)


def _envelope(x: np.ndarray, fs: int) -> np.ndarray:
    """3 ms Hilbert envelope; zero-padded to twice the length so the FFT does not wrap the end onto the start."""
    analytic = hilbert(x, N=next_fast_len(2 * x.size))[: x.size]
    return _smooth(np.abs(analytic), fs * TR_FAST_MS / 1000)


def _columns(x: np.ndarray) -> list[np.ndarray]:
    """1-D: [x]; 2-D (samples, channels): one array per channel."""
    return [x] if x.ndim == 1 else [x[:, c] for c in range(x.shape[1])]


def onset_strength(envelopes: list[np.ndarray], fs: int) -> np.ndarray:
    """0..1 per sample: how much each instant is an onset, for any of the envelopes.

    An onset is a rise of 6 to 12 dB (smoothstep) above the envelope's own
    maximum over the previous 150 ms, excluding the last 10 ms; the strongest
    envelope wins. All envelopes share one silence floor, relative to the
    loudest of the lot, so a nearly empty band cannot turn its noise into
    onsets. Used by transient restoration and by hybrid_bass.
    """
    floor = 10 ** (TR_FLOOR_DB / 20) * max(max(float(e.max()) for e in envelopes), 1e-300)
    width, gap = int(fs * TR_PAST_MS / 1000), int(fs * TR_GAP_MS / 1000)
    onset = np.zeros_like(envelopes[0])
    for env in envelopes:
        rise_db = 20 * np.log10(np.maximum(env, floor) / np.maximum(_past_max(env, width, gap), floor))
        t = np.clip((rise_db - TR_ONSET_DB[0]) / (TR_ONSET_DB[1] - TR_ONSET_DB[0]), 0.0, 1.0)
        onset = np.maximum(onset, t * t * (3 - 2 * t))
    return onset


def onset_mask(source: np.ndarray, fs: int, size: int, context: tuple[np.ndarray, ...] = ()) -> np.ndarray:
    """0..1 per sample: where transient restoration acts (see module docstring).

    Onsets (onset_strength) are looked for in `source`, the bass band (1-D,
    or 2-D samples x channels for one linked mask), and in each `context`
    signal (other bands of the input).
    """
    onset = onset_strength([_envelope(x, fs) for x in (*_columns(source), *context)], fs)
    mask = np.maximum.reduce([onset, _past_max(onset, int(1.5 * size)), _future_max(onset, size // 2)])
    # A running sum over a stretch of exact zeros differences to exactly 0, so
    # far from onsets the mask is exactly 0 (and the gain exactly 1).
    return np.clip(_smooth(mask, fs * TR_MASK_SMOOTH_MS / 1000), 0.0, 1.0)


def onset_bands(x: np.ndarray, fs: int, cutoff_hz: float) -> tuple[np.ndarray, ...]:
    """The input's cutoff..2x and 2x..4x cutoff bands (zero-phase 4th-order Butterworth)."""
    if x.size < 2:
        return ()
    bands = []
    for lo, hi in ((cutoff_hz, 2 * cutoff_hz), (2 * cutoff_hz, 4 * cutoff_hz)):
        sos = butter(2, [lo, hi], btype="bandpass", fs=fs, output="sos")
        pad = min(x.size - 1, 3 * (2 * len(sos) + 1))
        bands.append(sosfiltfilt(sos, x, padlen=pad))
    return tuple(bands)


def transient_gain(source: np.ndarray, harmonics: np.ndarray, fs: int, size: int,
                   strength: float, context: tuple[np.ndarray, ...] = (),
                   beat_guard_ms: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """(gain, mask) that gives the harmonics the source's attack envelope on onsets.

    gain = (ratio_source / ratio_harmonics) ** (strength * mask), with
    ratio = fast envelope / slow (size-sample) envelope; exactly 1 where mask = 0.
    2-D source and harmonics (samples x channels): one linked gain for all
    channels, from the louder channel's envelope at each instant.
    """
    mask = onset_mask(source, fs, size, context)
    es = np.max([_envelope(x, fs) for x in _columns(source)], axis=0)
    if beat_guard_ms > 0:
        es = _follow(es, fs, beat_guard_ms)
    eh = np.max([_envelope(x, fs) for x in _columns(harmonics)], axis=0)
    ss, sh = _smooth(es, size), _smooth(eh, size)
    floor = 1e-6 * max(float(es.max()), 1e-300)
    rs = np.where(ss > floor, es / np.maximum(ss, floor), 0.0)
    rh = np.where(sh > floor, eh / np.maximum(sh, floor), 1.0)
    g = np.where(rh > 1e-9, rs / np.maximum(rh, 1e-9), 1.0)
    g = np.clip(g, 10 ** (TR_GAIN_DB[0] / 20), 10 ** (TR_GAIN_DB[1] / 20))
    gain = _smooth(g ** (strength * mask), fs * TR_GAIN_SMOOTH_MS / 1000)
    gain[_smooth((mask > 0).astype(float), fs * TR_GAIN_SMOOTH_MS / 1000) == 0] = 1.0
    return gain, mask


def _check_inputs(audio: object, spec: object) -> int:
    """Types only; the sample rate is checked once the spec is known to be enabled,
    so a disabled spec bypasses at any rate."""
    if not isinstance(audio, AudioBuffer):
        raise ValueError(f"audio must be an AudioBuffer, got {type(audio).__name__}")
    if not isinstance(spec, SpectralBassSpec):
        raise ValueError(f"spec must be a SpectralBassSpec, got {type(spec).__name__}")
    return audio.sample_rate


@dataclass(frozen=True)
class _Result:
    bass: AudioBuffer
    harmonics: AudioBuffer
    mean_peaks: float | None
    active_fraction: float | None
    transient_fraction: float | None


def _harmonics(audio: AudioBuffer, spec: SpectralBassSpec, valid_frames: int | None = None) -> _Result:
    fs = audio.sample_rate
    valid = audio.frames if valid_frames is None else valid_frames
    vb = spec.as_virtual_bass()
    chains = _chains(vb)
    bass = chains["split_low"].apply(audio)
    columns, frames, peaks, active = [], 0, 0, 0
    for c in range(audio.channels):
        y, n_frames, n_peaks, n_active = _synthesise_channel(bass.samples[:, c], spec, fs, valid)
        columns.append(y)
        frames, peaks, active = frames + n_frames, peaks + n_peaks, active + n_active
    masked = 0
    if spec.transient_restore > 0:
        def context(c: int) -> tuple[np.ndarray, ...]:
            wide = spec.onset_detector == "wide"
            return onset_bands(audio.samples[:, c], fs, spec.cutoff_hz) if wide else ()

        if spec.link_transients and audio.channels > 1:
            linked = tuple(band for c in range(audio.channels) for band in context(c))
            gain, mask = transient_gain(bass.samples, np.column_stack(columns), fs, spec.fft_size,
                                        spec.transient_restore, linked, spec.beat_guard_ms)
            columns = [y * gain for y in columns]
            masked = int(np.count_nonzero(mask[:valid] > 0.01)) * audio.channels
        else:
            for c in range(audio.channels):
                gain, mask = transient_gain(bass.samples[:, c], columns[c], fs, spec.fft_size,
                                            spec.transient_restore, context(c), spec.beat_guard_ms)
                columns[c] = columns[c] * gain
                masked += int(np.count_nonzero(mask[:valid] > 0.01))
    shaped = np.column_stack(columns) * 10.0 ** (spec.harmonics_gain_db / 20.0)
    harmonics = chains["band"].apply(AudioBuffer._wrap(shaped, fs))
    return _Result(bass, harmonics,
                   None if frames == 0 else round(peaks / frames, 3),
                   None if frames == 0 else round(active / frames, 4),
                   None if spec.transient_restore == 0 or valid == 0
                   else round(masked / (valid * audio.channels), 4))


def generate_harmonics(audio: AudioBuffer, spec: SpectralBassSpec) -> tuple[AudioBuffer, AudioBuffer]:
    """(bass band that is replaced, harmonics that replace it), causal timing.

    Disabled spec: silence for both (nothing is replaced, nothing added).
    """
    _check_inputs(audio, spec)
    if not spec.enabled:
        silent = AudioBuffer._wrap(np.zeros_like(audio.samples), audio.sample_rate)
        return silent, silent
    spec.check_rate(audio.sample_rate)
    if audio.frames == 0:
        silent = AudioBuffer._wrap(np.zeros_like(audio.samples), audio.sample_rate)
        return silent, silent
    result = _harmonics(audio, spec)
    return result.bass, result.harmonics


def spectral_bass(
    audio: AudioBuffer, spec: SpectralBassSpec, boost: FilterChain | None = None
) -> tuple[AudioBuffer, SpectralBassReport]:
    """Process audio (offline, output time-aligned with the input) and return (output, report)."""
    fs = _check_inputs(audio, spec)
    if boost is not None and not isinstance(boost, FilterChain):
        raise ValueError(f"boost must be a FilterChain or None, got {type(boost).__name__}")
    vb = spec.as_virtual_bass()
    n, ch = audio.frames, audio.channels

    def report(out: AudioBuffer, bypassed: bool, result: _Result | None, bass_rms=0.0, harm_rms=0.0, shift=0):
        def db(v: float) -> float | None:
            return None if v <= 0 else round(float(lin_to_db(v)), 2)
        return SpectralBassReport(
            spec=spec.to_dict(), bypassed=bypassed, sample_rate=fs, input_frames=n, output_frames=out.frames,
            path_offset_samples=shift, added_latency_samples=0,
            bass_band_rms_dbfs=db(bass_rms), harmonics_rms_dbfs=db(harm_rms),
            mean_peaks_per_frame=None if result is None else result.mean_peaks,
            active_fraction=None if result is None else result.active_fraction,
            transient_fraction=None if result is None else result.transient_fraction,
            output_true_peak_dbtp=None if bypassed or out.peak == 0 else round(float(true_peak_dbtp(out)), 2),
        )

    if not spec.enabled:  # exact bypass, before any computation (and at any sample rate)
        return audio, report(audio, True, None)
    spec.check_rate(fs)
    shift = path_offset_samples(vb, fs, boost)
    if n == 0:
        return audio, report(audio, False, None, shift=shift)

    padded = AudioBuffer._wrap(np.vstack([audio.samples, np.zeros((shift, ch))]), fs)
    result = _harmonics(padded, spec, valid_frames=n)
    dry = dry_path(audio, vb)
    if boost is not None:
        dry = boost.apply(dry)
    harmonics = result.harmonics.samples[shift: shift + n]
    out = AudioBuffer._wrap(dry.samples + harmonics, fs)
    return out, report(out, False, result,
                       float(np.sqrt(np.mean(result.bass.samples[:n] ** 2))),
                       float(np.sqrt(np.mean(harmonics ** 2))), shift=shift)