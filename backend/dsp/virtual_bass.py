"""Virtual bass for boomSound: the missing-fundamental effect (NLD variant).

A small speaker cannot reproduce content below its cutoff. Virtual bass
replaces that content with its harmonics, which the speaker can play; the
auditory system reconstructs the missing fundamental from them.

Signal flow (offline, one AudioBuffer in, one out):

    input ─┬─ high-pass LR4 @ cutoff ─────────────── [boost] ── dry ──┐
           │                                                           + ── out
           └─ low-pass LR4 @ cutoff ─ high-pass @ bass_min ─ NLD ─ band-pass ─ gain ┘
                                                    (x oversample)   cutoff..upper

Design notes (each one is a decision, with its reason):

* NLD. "full_wave" (|x|) gives even harmonics only; "arctan" gives odd
  harmonics only; "mixed" blends both with harmonic_balance b in [0, 1]:
  y = sqrt(1 - b) * even + sqrt(b) * odd. On a sine, even and odd
  harmonics are orthogonal, so their energies add: (1 - b) + b = 1 and the
  blend keeps the calibrated power for every b.
* Linear-part removal. arctan passes a strong copy of its input; its linear
  part b1 (exact projection on a unit sine) is subtracted. Exact for a
  normalised sine, approximate otherwise. The report measures, per channel
  and before the band-pass, the share of NLD output energy still linearly
  correlated with the NLD input (linear_residual_db). Measured for arctan:
  sine -55 dB, kick -116 dB, two tones -33 dB, noise -14 dB; full_wave
  stays below -31 dB on all of them. The band-pass removes most of it.
* Calibration, and its limits. At harmonics_gain_db = 0 the harmonics leave
  the NLD with the energy of the bass they replace, for a steady sine,
  whatever the NLD. It does not hold after the band-pass (harmonics outside
  cutoff..band_upper_hz are removed, and the 2nd harmonic of a fundamental
  just below cutoff loses a few dB to the band's high-pass), nor for several
  simultaneous components (part of the energy goes into intermodulation),
  nor with envelope_enabled=False (then only for a full-scale sine).
* bass_min_hz. A high-pass before the NLD keeps DC, rumble and infrasonic
  content out: |x| turns any of them into broadband junk.
* Envelope normalisation (envelope_enabled, default on). The NLD runs on
  x / env and is scaled back by env, so harmonic level follows the bass
  level linearly (arctan alone would not). Off: for comparison only;
  fundamental removal then fails at low levels, where arctan is almost
  linear (measured residual 0 dB at -20 dBFS). x / env is clipped to
  +-NORMALISED_CLIP; the report gives the share of clipped samples.
* Activity floor. An absolute numerical guard (EPSILON) protects the
  division only; whether bass is "present" is decided separately by an
  activity floor (default -80 dBFS) with a 10 dB smoothstep knee, so
  near-silent bass produces nothing instead of amplified noise.
* Envelope smoothing is zero-phase (possible offline only). Buffers too
  short for sosfiltfilt (<= 15 samples at order 4) use a constant envelope
  equal to their RMS amplitude: defined behaviour instead of an exception.
* Stereo (stereo_link). Off (default): each channel has its own envelope,
  so each channel's harmonics follow its own bass with the same timbre.
  On: both share the louder channel's envelope; levels still follow the
  bass, but the quieter channel gets fewer high harmonics (arctan, R at
  -6 dB: 5th vs 3rd harmonic -15.0 dB instead of -10.9 dB).
* Oversampling 1x/2x/4x/8x around the NLD (polyphase, zero-phase). Default
  2x, on measurement with fundamentals that do not divide the sample rate
  (otherwise aliases land on harmonics and hide): |x| has a corner at zero
  and aliases, -12 dB per doubling; at 1x the worst case (cutoff 250 Hz,
  f0 212 Hz) is -74.6 dB, at 2x -86.6 dB. arctan stays below -120 dB even at
  drive 20 (-126 dB at 1x).
  Reproduce with experiments/aliasing_study.py.
* Intermodulation, the main limit of this variant. An NLD applied to
  several simultaneous components makes sum and difference products, not
  only harmonics. Real bass notes are not sines: their partials
  intermodulate too, but for a harmonic note the products fall on its own
  series. Two notes, or bass + kick, produce new frequencies. Share of
  harmonic energy off both tones' series (cutoff 80 Hz, tones 35 Hz + a
  semitone .. major sixth, median; experiments/imd_study.py):
      second tone      0 dB    -6 dB   -12 dB   -20 dB
      single band    -0.2     -1.4     -5.1    -12.3   (mixed; others alike)
      3-band LR4     -0.9     -2.8     -6.4    -12.7
  A crossover-based multiband barely helps; spectral_bass.py separates the
  components instead. Energy shares, not audibility: listening decides.
* Path alignment. The harmonic path lags the dry path. "reference" lines
  them up at a reference fundamental f0 and its characteristic harmonic:
  2 f0 for full_wave, 3 f0 for arctan, an energy-weighted blend for mixed;
  the boost chain's group delay, when given, is counted on the dry side.
  Default f0 = sqrt(bass_min_hz x cutoff_hz), the log centre of the
  replaced band. Limits: the alignment is exact at that one pair of
  frequencies only; filter group delay varies with frequency, so other
  notes are aligned approximately (a kick sweeping 120 -> 50 Hz gets its
  harmonics up to a few ms early). "none" applies no correction.
* Latency. Two separate quantities: the path offset above, and the latency
  added to the output (added_latency_samples = output_frames - input_frames).
  "offline" (default): the harmonics are advanced by the path offset over
  zero padding instead of delaying the dry path, so the output starts with
  the input, keeps its length and loses no sample; added latency 0. Needed
  for A/B: a candidate shifted by a few ms against the original jumps when
  switching. "delayed_dry": the dry path is delayed by the offset and the
  output is longer by it, so the tail is kept; this is the timing a
  real-time DSP would have, but the processing is still offline (zero-phase
  envelope). In both modes the group delay of the filters themselves
  (split, band-pass) is not removed.
* Presets keep intent. upper_hz and alignment_f0_hz may be None ("auto");
  to_dict keeps None, so a preset follows a later change of cutoff. The
  values actually used are band_upper_hz and reference_f0_hz.
* Dry bass (dry_bass_db). With highpass_dry=True the dry path keeps the
  original bass below cutoff at dry_bass_db (None = removed entirely, the
  LR4 high-pass alone; -6 = kept 6 dB down; 0 = kept whole). The dry path is
  high-pass + gain x low-pass of the same LR4 pair, whose sum is all-pass, so
  0 dB keeps the full magnitude. Reason: on a speaker that rolls off at the
  cutoff, removing the dry bass as well cuts the region where a kick's punch
  lives twice (about 9 dB at the cutoff instead of 3). highpass_dry=False
  keeps the dry path untouched and does not take dry_bass_db.
* enabled=False is an exact bypass, checked before anything else:
  virtual_bass returns the input buffer itself, generate_harmonics returns
  silence for both bands.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Literal

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from .audio_engine import AudioBuffer, _validate_rate
from .filters import FilterChain, FilterSpec, _integer, _real
from .levels import lin_to_db, true_peak_dbtp

NLDKind = Literal["full_wave", "arctan", "mixed"]
Alignment = Literal["reference", "none"]
LatencyMode = Literal["offline", "delayed_dry"]

NLD_KINDS = ("full_wave", "arctan", "mixed")
ALIGNMENTS = ("reference", "none")
LATENCY_MODES = ("offline", "delayed_dry")
OVERSAMPLE_FACTORS = (1, 2, 4, 8)
SPEC_FIELDS = (
    "cutoff_hz", "nld", "harmonic_balance", "harmonics_gain_db", "upper_hz", "drive",
    "bass_min_hz", "highpass_dry", "alignment", "alignment_f0_hz", "latency_mode",
    "oversample", "activity_floor_dbfs", "envelope_enabled", "stereo_link", "enabled", "dry_bass_db",
)

MIN_CUTOFF_HZ, MAX_CUTOFF_HZ = 30.0, 250.0
MAX_UPPER_HZ = 2000.0
MIN_UPPER_RATIO = 2.0         # nominal room for H2 of a fundamental near cutoff; H3 needs more
MIN_BASS_MIN_HZ, MAX_BASS_MIN_RATIO = 5.0, 0.8   # bass_min_hz <= 0.8 x cutoff
MAX_HARMONICS_GAIN_DB = 24.0
MIN_DRY_BASS_DB = -60.0
MIN_DRIVE, MAX_DRIVE = 1.0, 20.0
MIN_FLOOR_DBFS, MAX_FLOOR_DBFS = -120.0, -40.0
ACTIVITY_KNEE_DB = 10.0      # harmonics fade from full at the floor to zero 10 dB below
EPSILON = 1e-12              # numerical guard for the envelope division only
ENVELOPE_RATIO = 0.25        # envelope smoother at cutoff / 4
ENVELOPE_ORDER = 4
NORMALISED_CLIP = 4.0        # x / env can overshoot at onsets; keep the NLD in range


# --- NLD maths --------------------------------------------------------------------

def _nld_raw(x: np.ndarray, kind: str, drive: float) -> np.ndarray:
    if kind == "full_wave":
        return np.abs(x)
    return np.arctan(drive * x) / np.arctan(drive)


@lru_cache(maxsize=64)
def _unit_sine_constants(kind: str, drive: float) -> tuple[float, float]:
    """(linear part b1, calibration scale) of a pure NLD on one period of a unit sine."""
    n = 1 << 14
    spectrum = np.fft.rfft(_nld_raw(np.sin(2 * np.pi * np.arange(n) / n), kind, drive)) / n
    b1 = float(-2.0 * spectrum[1].imag)
    harmonic_energy = float((2.0 * np.abs(spectrum[2:]) ** 2).sum())
    return b1, float(np.sqrt(0.5 / harmonic_energy))


def _shape(xn: np.ndarray, spec: "VirtualBassSpec") -> np.ndarray:
    """Calibrated harmonics from the envelope-normalised bass, linear part removed."""
    def part(kind: str) -> np.ndarray:
        b1, scale = _unit_sine_constants(kind, spec.drive)
        return scale * (_nld_raw(xn, kind, spec.drive) - b1 * xn)

    if spec.nld == "mixed":
        b = spec.harmonic_balance
        return np.sqrt(1.0 - b) * part("full_wave") + np.sqrt(b) * part("arctan")
    return part(spec.nld)


# --- parameters --------------------------------------------------------------------

def _choice(name: str, value: object, options: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in options:
        raise ValueError(f"Unknown {name} {value!r}; expected one of {options}")
    return value


@dataclass(frozen=True)
class VirtualBassSpec:
    """Parameters of the virtual bass, independent of the sample rate.

    cutoff_hz            speaker's lower limit; content below is replaced
    nld                  "full_wave" (even), "arctan" (odd) or "mixed"
    harmonic_balance     mixed only: 0 = all even, 1 = all odd
    harmonics_gain_db    harmonics vs the bass they replace (0 = same energy;
                         default -6 dB to start from a gentle setting)
    upper_hz             top of the harmonic band; None = 4 x cutoff (auto)
    drive                arctan steepness: more drive, stronger high harmonics
    bass_min_hz          high-pass before the NLD (DC, rumble, infrasonics)
    highpass_dry         True: remove the bass from the dry path
    dry_bass_db          with highpass_dry: original bass left in the dry
                         path, -60..0 dB; None = removed entirely
    alignment            "reference" or "none"
    alignment_f0_hz      reference fundamental; None = sqrt(bass_min x cutoff)
    latency_mode         "offline" (no added latency) or "delayed_dry"
    oversample           1, 2, 4 or 8 around the NLD
    activity_floor_dbfs  bass envelope below this fades harmonics out
    envelope_enabled     normalise the NLD input by the envelope (compare off/on)
    stereo_link          one shared envelope for both channels (louder one)
    enabled              False = exact bypass
    """

    cutoff_hz: float = 80.0
    nld: NLDKind = "mixed"
    harmonic_balance: float = 0.5
    harmonics_gain_db: float = -6.0
    upper_hz: float | None = None
    drive: float = 4.0
    bass_min_hz: float = 20.0
    highpass_dry: bool = True
    alignment: Alignment = "reference"
    alignment_f0_hz: float | None = None
    latency_mode: LatencyMode = "offline"
    oversample: int = 2
    activity_floor_dbfs: float = -80.0
    envelope_enabled: bool = True
    stereo_link: bool = False
    enabled: bool = True
    dry_bass_db: float | None = None

    def __post_init__(self) -> None:
        _choice("nld", self.nld, NLD_KINDS)
        _choice("alignment", self.alignment, ALIGNMENTS)
        _choice("latency_mode", self.latency_mode, LATENCY_MODES)
        for flag in ("highpass_dry", "envelope_enabled", "stereo_link", "enabled"):
            if not isinstance(getattr(self, flag), (bool, np.bool_)):
                raise ValueError(f"{flag} must be True or False, got {getattr(self, flag)!r}")
        cutoff = _real("cutoff_hz", self.cutoff_hz, MIN_CUTOFF_HZ, MAX_CUTOFF_HZ)
        upper = None if self.upper_hz is None else _real("upper_hz", self.upper_hz, 1.0, MAX_UPPER_HZ)
        bass_min = _real("bass_min_hz", self.bass_min_hz, MIN_BASS_MIN_HZ, MAX_BASS_MIN_RATIO * cutoff)
        f0 = None if self.alignment_f0_hz is None else _real("alignment_f0_hz", self.alignment_f0_hz, bass_min, cutoff)
        oversample = _integer("oversample", self.oversample)
        if oversample not in OVERSAMPLE_FACTORS:
            raise ValueError(f"oversample must be one of {OVERSAMPLE_FACTORS}, got {oversample}")
        normalised = {
            "cutoff_hz": cutoff,
            "upper_hz": upper,
            "bass_min_hz": bass_min,
            "alignment_f0_hz": f0,
            "oversample": oversample,
            "harmonic_balance": _real("harmonic_balance", self.harmonic_balance, 0.0, 1.0),
            "harmonics_gain_db": _real("harmonics_gain_db", self.harmonics_gain_db,
                                       -MAX_HARMONICS_GAIN_DB, MAX_HARMONICS_GAIN_DB),
            "drive": _real("drive", self.drive, MIN_DRIVE, MAX_DRIVE),
            "activity_floor_dbfs": _real("activity_floor_dbfs", self.activity_floor_dbfs,
                                         MIN_FLOOR_DBFS, MAX_FLOOR_DBFS),
            "highpass_dry": bool(self.highpass_dry),
            "envelope_enabled": bool(self.envelope_enabled),
            "stereo_link": bool(self.stereo_link),
            "enabled": bool(self.enabled),
            "dry_bass_db": None if self.dry_bass_db is None
            else _real("dry_bass_db", self.dry_bass_db, MIN_DRY_BASS_DB, 0.0),
        }
        for name, value in normalised.items():
            object.__setattr__(self, name, value)
        if self.dry_bass_db is not None and not self.highpass_dry:
            raise ValueError("dry_bass_db applies only with highpass_dry=True "
                             "(highpass_dry=False already keeps all the dry bass)")
        if self.band_upper_hz < MIN_UPPER_RATIO * cutoff:
            raise ValueError(
                f"upper_hz ({self.band_upper_hz} Hz) must be at least {MIN_UPPER_RATIO} x cutoff_hz ({cutoff} Hz)"
            )

    @property
    def band_upper_hz(self) -> float:
        """Top of the harmonic band actually used (resolves upper_hz=None)."""
        return 4.0 * self.cutoff_hz if self.upper_hz is None else self.upper_hz

    @property
    def reference_f0_hz(self) -> float:
        """Alignment reference actually used (resolves alignment_f0_hz=None)."""
        return float(np.sqrt(self.bass_min_hz * self.cutoff_hz)) if self.alignment_f0_hz is None \
            else self.alignment_f0_hz

    def check_rate(self, sample_rate: int) -> int:
        sample_rate = _validate_rate(sample_rate)
        if self.band_upper_hz >= 0.45 * sample_rate:
            raise ValueError(f"upper_hz ({self.band_upper_hz} Hz) is too close to Nyquist at {sample_rate} Hz")
        return sample_rate

    def to_dict(self) -> dict:
        """Parameters as given: None stays None, so "auto" survives a preset."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: object) -> "VirtualBassSpec":
        """Build from untrusted data (a preset, a request from the frontend)."""
        if not isinstance(data, dict):
            raise ValueError(f"virtual bass spec must be a JSON object, got {type(data).__name__}")
        unknown = set(data) - set(SPEC_FIELDS)
        if unknown:
            raise ValueError(f"unknown virtual bass keys: {sorted(unknown)}")
        return cls(**data)


@dataclass(frozen=True)
class VirtualBassReport:
    """What the processing did, for the experiment log and the frontend."""

    spec: dict
    bypassed: bool
    sample_rate: int
    input_frames: int
    output_frames: int
    path_offset_samples: int        # harmonics lag the dry path by this much (before correction)
    added_latency_samples: int      # output_frames - input_frames
    added_latency_ms: float
    bass_band_rms_dbfs: float | None
    harmonics_rms_dbfs: float | None
    linear_residual_db: float | None    # NLD output energy still linear in its input, pre band-pass
    active_fraction: float | None       # share of input samples (all channels, at the NLD's rate)
                                        # whose activity weight exceeds 0.5
    clipped_fraction: float | None      # share of active samples where |x / env| hit NORMALISED_CLIP
    output_true_peak_dbtp: float | None # estimate; may exceed 0 before level matching

    def to_dict(self) -> dict:
        return asdict(self)


# --- filters and alignment ----------------------------------------------------------

def _chains(spec: VirtualBassSpec) -> dict[str, FilterChain]:
    cut = spec.cutoff_hz
    lr4 = dict(order=4, alignment="linkwitz_riley")
    return {
        "split_low": FilterChain([FilterSpec("lowpass", cut, **lr4), FilterSpec("highpass", spec.bass_min_hz, order=4)]),
        "split_high": FilterChain([FilterSpec("highpass", cut, **lr4)]),
        "dry_low": FilterChain([FilterSpec("lowpass", cut, **lr4)]),
        "band": FilterChain([FilterSpec("highpass", cut, **lr4), FilterSpec("lowpass", spec.band_upper_hz, order=4)]),
    }


def _path_delay_ms(spec: VirtualBassSpec, fs: int, order: int, boost: FilterChain | None) -> float:
    """Harmonic path minus dry path, in ms, at f0 and its `order`-th harmonic."""
    chains = _chains(spec)
    f0 = spec.reference_f0_hz
    fk = order * f0
    if fk >= 0.45 * fs:
        return 0.0
    harmonic = chains["split_low"].group_delay_ms(np.array([f0]), fs)[0] + \
        chains["band"].group_delay_ms(np.array([fk]), fs)[0]
    dry = chains["split_high"].group_delay_ms(np.array([fk]), fs)[0] if spec.highpass_dry else 0.0
    if boost is not None:
        dry += boost.group_delay_ms(np.array([fk]), fs)[0]
    return harmonic - dry


def path_offset_samples(spec: VirtualBassSpec, sample_rate: int, boost: FilterChain | None = None) -> int:
    """Samples by which the harmonics lag the dry path at the reference.

    The reference harmonic is the one the NLD produces first: 2 f0 for
    full_wave, 3 f0 for arctan; mixed weighs the two delays by the energy
    each part contributes, (1 - b) and b. A boost chain delays the dry path
    too, so it shortens the offset.
    """
    fs = spec.check_rate(sample_rate)
    if spec.alignment == "none":
        return 0
    if spec.nld == "full_wave":
        ms = _path_delay_ms(spec, fs, 2, boost)
    elif spec.nld == "arctan":
        ms = _path_delay_ms(spec, fs, 3, boost)
    else:
        b = spec.harmonic_balance
        ms = (1.0 - b) * _path_delay_ms(spec, fs, 2, boost) + b * _path_delay_ms(spec, fs, 3, boost)
    return max(0, int(round(ms * fs / 1000.0)))


def dry_path(audio: AudioBuffer, spec: VirtualBassSpec) -> AudioBuffer:
    """The dry path before any boost: LR4 high-pass plus the kept share of the bass."""
    if not spec.highpass_dry:
        return audio
    chains = _chains(spec)
    high = chains["split_high"].apply(audio)
    if spec.dry_bass_db is None:
        return high
    low = chains["dry_low"].apply(audio)
    gain = 10.0 ** (spec.dry_bass_db / 20.0)
    return AudioBuffer._wrap(high.samples + gain * low.samples, audio.sample_rate)


# --- envelope ---------------------------------------------------------------------------

def _envelope(x: np.ndarray, cutoff_hz: float, fs: int) -> np.ndarray:
    """Amplitude envelope per channel: sqrt(2 * lowpass(x^2)), zero-phase.

    Buffers too short for sosfiltfilt get a constant envelope equal to their
    RMS amplitude (sqrt(2) x RMS), so a 1-sample buffer is still defined.
    """
    sos = butter(ENVELOPE_ORDER, ENVELOPE_RATIO * cutoff_hz, btype="lowpass", fs=fs, output="sos")
    padlen = 3 * (2 * sos.shape[0] + 1)
    if x.shape[0] <= padlen:
        amplitude = np.sqrt(2.0 * np.mean(x ** 2, axis=0, keepdims=True))
        return np.broadcast_to(amplitude, x.shape).copy()
    power = sosfiltfilt(sos, x ** 2, axis=0)
    return np.sqrt(2.0 * np.maximum(power, 0.0))


def _activity(env: np.ndarray, floor_dbfs: float) -> np.ndarray:
    """1 above the floor, 0 at floor - knee, smoothstep in between (no hard gate)."""
    with np.errstate(divide="ignore"):
        env_db = 20.0 * np.log10(np.maximum(env, EPSILON))
    t = np.clip((env_db - (floor_dbfs - ACTIVITY_KNEE_DB)) / ACTIVITY_KNEE_DB, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _linear_residual_db(y: np.ndarray, x: np.ndarray) -> float | None:
    """Per channel, energy of the least-squares projection of y on x; summed; vs y's energy.

    Channels with no input energy contribute nothing (no absolute epsilon:
    any non-zero input, however quiet, is projected exactly).
    """
    total = float(np.sum(y * y))
    if total <= 0:
        return None
    proj = 0.0
    for c in range(y.shape[1]):
        xx = float(np.dot(x[:, c], x[:, c]))
        if xx > 0:
            proj += float(np.dot(y[:, c], x[:, c])) ** 2 / xx
    return round(float(10.0 * np.log10(max(proj / total, 1e-30))), 2)


# --- processing ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _Harmonics:
    bass: AudioBuffer
    harmonics: AudioBuffer
    residual_db: float | None
    active_fraction: float | None
    clipped_fraction: float | None


def _harmonics(audio: AudioBuffer, spec: VirtualBassSpec, valid_frames: int | None = None) -> _Harmonics:
    """valid_frames: how many leading frames are real input (the rest is padding)."""
    fs = audio.sample_rate
    valid = audio.frames if valid_frames is None else valid_frames
    chains = _chains(spec)
    bass = chains["split_low"].apply(audio)
    x = bass.samples
    k = spec.oversample
    xu = resample_poly(x, k, 1, axis=0) if k > 1 else x

    env = _envelope(xu, spec.cutoff_hz, fs * k)
    if spec.stereo_link and env.shape[1] > 1:
        env = np.broadcast_to(env.max(axis=1, keepdims=True), env.shape).copy()
    weight = _activity(env, spec.activity_floor_dbfs)
    if spec.envelope_enabled:
        ratio = xu / np.maximum(env, EPSILON)
        clipped = np.abs(ratio) >= NORMALISED_CLIP
        xn = np.clip(ratio, -NORMALISED_CLIP, NORMALISED_CLIP)
        shaped = _shape(xn, spec) * env * weight
    else:
        clipped = np.zeros(xu.shape, bool)
        shaped = _shape(xu, spec) * weight

    # Diagnostics over the real input only (padding excluded).
    m = valid * k
    w_valid = weight[:m]
    residual_db = active_fraction = clipped_fraction = None
    if m and np.any(w_valid > 0):
        active = w_valid > 0.5
        active_fraction = round(float(np.mean(active)), 4)
        clipped_fraction = round(float(np.mean(clipped[:m][active])), 6) if np.any(active) else 0.0
        residual_db = _linear_residual_db(shaped[:m], xu[:m])

    if k > 1:
        shaped = resample_poly(shaped, 1, k, axis=0)[: audio.frames]
    shaped *= 10.0 ** (spec.harmonics_gain_db / 20.0)
    harmonics = chains["band"].apply(AudioBuffer._wrap(shaped, fs))
    return _Harmonics(bass, harmonics, residual_db, active_fraction, clipped_fraction)


def _check_inputs(audio: object, spec: object) -> int:
    if not isinstance(audio, AudioBuffer):
        raise ValueError(f"audio must be an AudioBuffer, got {type(audio).__name__}")
    if not isinstance(spec, VirtualBassSpec):
        raise ValueError(f"spec must be a VirtualBassSpec, got {type(spec).__name__}")
    return spec.check_rate(audio.sample_rate)


def generate_harmonics(audio: AudioBuffer, spec: VirtualBassSpec) -> tuple[AudioBuffer, AudioBuffer]:
    """(bass band that is replaced, harmonics that replace it), causal timing.

    Disabled spec: silence for both (nothing is replaced, nothing added).
    """
    _check_inputs(audio, spec)
    if not spec.enabled or audio.frames == 0:
        silent = AudioBuffer._wrap(np.zeros_like(audio.samples), audio.sample_rate)
        return silent, silent
    result = _harmonics(audio, spec)
    return result.bass, result.harmonics


def virtual_bass(
    audio: AudioBuffer, spec: VirtualBassSpec, boost: FilterChain | None = None
) -> tuple[AudioBuffer, VirtualBassReport]:
    """Process audio and return (output, report).

    boost: optional FilterChain on the dry path only (the hybrid candidate);
    its group delay is included in the path alignment.
    """
    fs = _check_inputs(audio, spec)
    if boost is not None and not isinstance(boost, FilterChain):
        raise ValueError(f"boost must be a FilterChain or None, got {type(boost).__name__}")
    n, ch = audio.frames, audio.channels

    def report(out: AudioBuffer, *, bypassed: bool, shift: int, result: _Harmonics | None = None,
               bass_rms: float = 0.0, harmonics_rms: float = 0.0) -> VirtualBassReport:
        def db(value: float) -> float | None:
            return None if value <= 0 else round(float(lin_to_db(value)), 2)
        latency = out.frames - n
        return VirtualBassReport(
            spec=spec.to_dict(), bypassed=bypassed, sample_rate=fs, input_frames=n,
            output_frames=out.frames, path_offset_samples=shift, added_latency_samples=latency,
            added_latency_ms=round(1000.0 * latency / fs, 3),
            bass_band_rms_dbfs=db(bass_rms), harmonics_rms_dbfs=db(harmonics_rms),
            linear_residual_db=None if result is None else result.residual_db,
            active_fraction=None if result is None else result.active_fraction,
            clipped_fraction=None if result is None else result.clipped_fraction,
            output_true_peak_dbtp=None if bypassed or out.peak == 0 else round(float(true_peak_dbtp(out)), 2),
        )

    if not spec.enabled:  # exact bypass, before any computation
        return audio, report(audio, bypassed=True, shift=0)
    shift = path_offset_samples(spec, fs, boost)
    if n == 0:
        return audio, report(audio, bypassed=False, shift=shift)

    # Pad the input with `shift` zeros so the harmonic path has room to
    # finish: nothing at the end of either path is thrown away.
    padded = AudioBuffer._wrap(np.vstack([audio.samples, np.zeros((shift, ch))]), fs)
    result = _harmonics(padded, spec, valid_frames=n)
    dry = dry_path(audio, spec)
    if boost is not None:
        dry = boost.apply(dry)
    if spec.latency_mode == "offline":
        # Advance the harmonics instead of delaying the dry path.
        harmonics = result.harmonics.samples[shift: shift + n]
        out_samples = dry.samples + harmonics
    else:
        # Delay the dry path, keep the tail; output is longer by `shift`.
        harmonics = result.harmonics.samples
        out_samples = np.vstack([np.zeros((shift, ch)), dry.samples]) + harmonics
    out = AudioBuffer._wrap(out_samples, fs)
    return out, report(out, bypassed=False, shift=shift, result=result,
                       bass_rms=float(np.sqrt(np.mean(result.bass.samples[:n] ** 2))),
                       harmonics_rms=float(np.sqrt(np.mean(harmonics ** 2))))