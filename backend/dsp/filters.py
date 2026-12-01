"""Linear DSP for boomSound: parametric EQ, high/low-pass, crossovers.

Filters are described by sample-rate-independent specs (FilterSpec) and
designed into second-order sections (SOS) only when a sample rate is known.
This keeps presets portable: the same JSON works at 44.1, 48 or 96 kHz.

Peaking and shelving filters use the RBJ Audio EQ Cookbook (bilinear
transform, pre-warped at the centre/corner frequency). Butterworth and
Linkwitz-Riley filters come from scipy.signal.butter in SOS form.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from typing import Iterable, Literal, Sequence

import numpy as np
from scipy.signal import butter, group_delay, sosfilt, sosfreqz

from .audio_engine import AudioBuffer, _validate_rate

FilterKind = Literal["peaking", "low_shelf", "high_shelf", "highpass", "lowpass"]
Alignment = Literal["butterworth", "linkwitz_riley", "q"]
BiquadConvention = Literal["standard", "minidsp"]

KINDS = ("peaking", "low_shelf", "high_shelf", "highpass", "lowpass")
ALIGNMENTS = ("butterworth", "linkwitz_riley", "q")
SPEC_FIELDS = ("kind", "freq", "q", "gain_db", "order", "alignment", "enabled")
IDENTITY_SOS = np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]])
BUTTERWORTH_Q = 1.0 / np.sqrt(2.0)

# Sanity bounds. Values outside them are almost certainly typos (a slider
# sending 1000 instead of 10) and produce coefficients large enough to
# overflow downstream. Widen them deliberately if a use case needs it.
MAX_GAIN_DB = 48.0
MIN_Q, MAX_Q = 0.05, 50.0
# Below ~1 Hz the poles sit so close to the unit circle that float64
# rounding can push them outside (an 8th-order high-pass at 1e-4 Hz is
# unstable at 48 kHz). Nothing audible lives down there anyway.
MIN_FREQ_HZ = 1.0


def _real(name: str, value: object, low: float, high: float, *, low_inclusive: bool = True) -> float:
    """A real number in range; rejects bool, strings, None, NaN and inf."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a number, got {type(value).__name__} {value!r}")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    too_low = value < low if low_inclusive else value <= low
    if too_low or value > high:
        bracket = "[" if low_inclusive else "("
        raise ValueError(f"{name} must be in {bracket}{low}, {high}], got {value}")
    return value


def _integer(name: str, value: object) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__} {value!r}")
    return int(value)


@dataclass(frozen=True)
class FilterSpec:
    """One filter block.

    kind       peaking | low_shelf | high_shelf | highpass | lowpass
    freq       centre (peaking) or corner frequency in Hz
    q          bandwidth for peaking/shelves; resonance for alignment="q"
    gain_db    boost/cut for peaking and shelves (ignored by pass filters)
    order      slope of pass filters: 6 dB/oct per order
    alignment  pass filters only:
               butterworth     maximally flat, -3 dB at freq
               linkwitz_riley  two cascaded Butterworths, -6 dB at freq;
                               use in pairs for crossovers (even orders)
               q               2nd-order filter with adjustable Q, e.g. a
                               resonant subsonic high-pass (Q > 0.707 adds a
                               bump just above freq)
    """

    kind: FilterKind
    freq: float
    q: float = BUTTERWORTH_Q
    gain_db: float = 0.0
    order: int = 2
    alignment: Alignment = "butterworth"
    enabled: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or self.kind not in KINDS:
            raise ValueError(f"Unknown filter kind {self.kind!r}; expected one of {KINDS}")
        if not isinstance(self.alignment, str) or self.alignment not in ALIGNMENTS:
            raise ValueError(f"Unknown alignment {self.alignment!r}; expected one of {ALIGNMENTS}")
        if not isinstance(self.enabled, (bool, np.bool_)):
            # "no", 0 or None would silently mean on/off: demand a real bool.
            raise ValueError(f"enabled must be True or False, got {self.enabled!r}")

        # Normalise to plain Python types so presets always serialise to JSON.
        normalised = {
            "freq": _real("freq", self.freq, MIN_FREQ_HZ, 1e6),
            "q": _real("q", self.q, MIN_Q, MAX_Q),
            "gain_db": _real("gain_db", self.gain_db, -MAX_GAIN_DB, MAX_GAIN_DB),
            "order": _integer("order", self.order),
            "enabled": bool(self.enabled),
        }
        for name, value in normalised.items():
            object.__setattr__(self, name, value)

        if self.kind in ("highpass", "lowpass"):
            if self.alignment == "butterworth" and not 1 <= self.order <= 8:
                raise ValueError(f"Butterworth order must be between 1 and 8, got {self.order}")
            if self.alignment == "linkwitz_riley" and self.order not in (2, 4, 6, 8):
                raise ValueError(f"Linkwitz-Riley order must be 2, 4, 6 or 8, got {self.order}")
            if self.alignment == "q" and self.order != 2:
                raise ValueError('alignment="q" is a 2nd-order filter; use order=2')

    def design(self, sample_rate: int) -> np.ndarray:
        """Return SOS coefficients, shape (n_sections, 6), a0 normalised to 1.

        A disabled filter is a bypass: it returns identity at any rate, even
        if its frequency would be invalid there.
        """
        sample_rate = _validate_rate(sample_rate)
        if not self.enabled:
            return IDENTITY_SOS.copy()
        nyquist = sample_rate / 2.0
        if self.freq >= nyquist:
            raise ValueError(f"{self.kind} at {self.freq} Hz is not below Nyquist ({nyquist} Hz)")

        sos = self._coefficients(sample_rate)
        problem = sos_problem(sos)
        if problem:
            raise ValueError(f"{self.kind} at {self.freq} Hz, {sample_rate} Hz: {problem}")
        return sos

    def _coefficients(self, sample_rate: int) -> np.ndarray:
        if self.kind == "peaking":
            return _rbj_peaking(self.freq, self.q, self.gain_db, sample_rate)
        if self.kind == "low_shelf":
            return _rbj_shelf(self.freq, self.q, self.gain_db, sample_rate, high=False)
        if self.kind == "high_shelf":
            return _rbj_shelf(self.freq, self.q, self.gain_db, sample_rate, high=True)

        btype = "highpass" if self.kind == "highpass" else "lowpass"
        if self.alignment == "q":
            return _rbj_pass(self.freq, self.q, sample_rate, high=btype == "highpass")
        if self.alignment == "butterworth":
            return butter(self.order, self.freq, btype=btype, fs=sample_rate, output="sos")
        half = butter(self.order // 2, self.freq, btype=btype, fs=sample_rate, output="sos")
        return np.vstack([half, half])


def sos_problem(sos: np.ndarray) -> str | None:
    """Why a set of second-order sections is unusable, or None if it is fine.

    Stability uses the exact "stability triangle" of a biquad with
    denominator 1 + a1 z^-1 + a2 z^-2: both poles are strictly inside the
    unit circle iff |a2| < 1 and |a1| < 1 + a2. Unlike np.roots, this has no
    root-finding error, which matters most when poles are close to the circle.
    """
    sos = np.asarray(sos, dtype=float)
    if sos.ndim != 2 or sos.shape[1] != 6 or sos.shape[0] == 0:
        return f"expected shape (n, 6), got {sos.shape}"
    if not np.all(np.isfinite(sos)):
        return "non-finite coefficients"
    if not np.allclose(sos[:, 3], 1.0):
        return "a0 is not normalised to 1"
    a1, a2 = sos[:, 4], sos[:, 5]
    unstable = (np.abs(a2) >= 1.0) | (np.abs(a1) >= 1.0 + a2)
    if np.any(unstable):
        return f"unstable section(s) {np.flatnonzero(unstable).tolist()} (poles on or outside the unit circle)"
    return None


def _normalise(b: Sequence[float], a: Sequence[float]) -> np.ndarray:
    return (np.concatenate([b, a]) / a[0])[None, :]


def _rbj_peaking(f0: float, q: float, gain_db: float, fs: int) -> np.ndarray:
    a_ = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / fs
    alpha = np.sin(w0) / (2.0 * q)
    cw = np.cos(w0)
    b = [1 + alpha * a_, -2 * cw, 1 - alpha * a_]
    a = [1 + alpha / a_, -2 * cw, 1 - alpha / a_]
    return _normalise(b, a)


def _rbj_shelf(f0: float, q: float, gain_db: float, fs: int, high: bool) -> np.ndarray:
    a_ = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / fs
    alpha = np.sin(w0) / (2.0 * q)
    cw, sa = np.cos(w0), 2.0 * np.sqrt(a_) * alpha
    s = 1.0 if high else -1.0  # the two cookbook shelves differ only by these signs
    b = [
        a_ * ((a_ + 1) + s * (a_ - 1) * cw + sa),
        -2 * s * a_ * ((a_ - 1) + s * (a_ + 1) * cw),
        a_ * ((a_ + 1) + s * (a_ - 1) * cw - sa),
    ]
    a = [
        (a_ + 1) - s * (a_ - 1) * cw + sa,
        2 * s * ((a_ - 1) - s * (a_ + 1) * cw),
        (a_ + 1) - s * (a_ - 1) * cw - sa,
    ]
    return _normalise(b, a)


def _rbj_pass(f0: float, q: float, fs: int, high: bool) -> np.ndarray:
    w0 = 2.0 * np.pi * f0 / fs
    alpha = np.sin(w0) / (2.0 * q)
    cw = np.cos(w0)
    if high:
        b = [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2]
    else:
        b = [(1 - cw) / 2, 1 - cw, (1 - cw) / 2]
    a = [1 + alpha, -2 * cw, 1 - alpha]
    return _normalise(b, a)


def log_frequencies(sample_rate: int, n_points: int = 512, f_min: float = 10.0) -> np.ndarray:
    """Log-spaced grid from f_min to just below Nyquist (always ascending)."""
    sample_rate = _validate_rate(sample_rate)
    n_points = _integer("n_points", n_points)
    if n_points < 2:
        raise ValueError(f"n_points must be at least 2, got {n_points}")
    f_max = 0.999 * sample_rate / 2.0
    f_min = _real("f_min", f_min, 0.0, f_max, low_inclusive=False)
    if f_min >= f_max:
        raise ValueError(f"f_min ({f_min} Hz) must be below {f_max:.1f} Hz at {sample_rate} Hz")
    return np.geomspace(f_min, f_max, n_points)


def _check_specs(filters: object) -> list[FilterSpec]:
    if filters is None or isinstance(filters, (str, bytes, dict, FilterSpec)):
        raise ValueError("filters must be a list of FilterSpec")
    try:
        specs = list(filters)
    except TypeError:
        raise ValueError(f"filters must be a list of FilterSpec, got {type(filters).__name__}") from None
    for i, spec in enumerate(specs):
        if not isinstance(spec, FilterSpec):
            raise ValueError(f"filter #{i} is a {type(spec).__name__}, not a FilterSpec "
                             "(use FilterChain.from_dict for JSON data)")
    return specs


@dataclass
class FilterChain:
    """Ordered list of filters applied in series (responses multiply)."""

    filters: list[FilterSpec] = field(default_factory=list)
    name: str = ""

    def __post_init__(self) -> None:
        self.filters = _check_specs(self.filters)  # also turns tuples into a list
        if not isinstance(self.name, str):
            raise ValueError(f"name must be a string, got {type(self.name).__name__}")

    def add(self, spec: FilterSpec) -> "FilterChain":
        self.filters.append(_check_specs([spec])[0])
        return self

    def sos(self, sample_rate: int) -> np.ndarray:
        sample_rate = _validate_rate(sample_rate)
        # Re-check: `filters` is a public list and may have been edited directly.
        sections = [f.design(sample_rate) for f in _check_specs(self.filters) if f.enabled]
        return np.vstack(sections) if sections else IDENTITY_SOS.copy()

    def response(self, freqs: np.ndarray, sample_rate: int) -> np.ndarray:
        """Complex frequency response H(e^jw) at the given frequencies (Hz)."""
        sample_rate = _validate_rate(sample_rate)
        freqs = np.atleast_1d(np.asarray(freqs, dtype=float))
        if freqs.ndim != 1:
            raise ValueError("freqs must be a 1-D array")
        if not np.all(np.isfinite(freqs)) or np.any(freqs < 0) or np.any(freqs > sample_rate / 2):
            raise ValueError(f"freqs must be finite and within [0, {sample_rate / 2}] Hz")
        if not freqs.size:
            return np.zeros(0, dtype=complex)
        _, h = sosfreqz(self.sos(sample_rate), worN=freqs, fs=sample_rate)
        return h

    def response_table(
        self, sample_rate: int, n_points: int = 512, f_min: float = 10.0
    ) -> dict[str, list[float]]:
        """Magnitude, unwrapped phase and group delay on a log grid, for plotting."""
        freqs = log_frequencies(sample_rate, n_points, f_min)
        h = self.response(freqs, sample_rate)
        phase = np.unwrap(np.angle(h))
        return {
            "freq_hz": freqs.round(3).tolist(),
            "magnitude_db": (20 * np.log10(np.maximum(np.abs(h), 1e-12))).round(3).tolist(),
            "phase_deg": np.degrees(phase).round(2).tolist(),
            "group_delay_ms": (self.group_delay_ms(freqs, sample_rate)).round(4).tolist(),
        }

    def group_delay_ms(self, freqs: np.ndarray, sample_rate: int) -> np.ndarray:
        """Exact group delay in milliseconds at the given frequencies.

        Computed analytically per section and summed (the group delay of a
        cascade is the sum of its parts), instead of differentiating the
        unwrapped phase numerically, which loses accuracy on a coarse grid.
        """
        self.response(freqs, sample_rate)  # same validation of freqs and rate
        freqs = np.atleast_1d(np.asarray(freqs, dtype=float))
        total = np.zeros_like(freqs)
        for section in self.sos(sample_rate):
            _, samples = group_delay((section[:3], section[3:]), w=freqs, fs=sample_rate)
            total += samples
        return total * 1e3 / sample_rate

    def max_gain_db(self, sample_rate: int, n_points: int = 2048) -> float:
        """Highest boost of the chain: digital headroom you must reserve."""
        h = self.response(log_frequencies(sample_rate, n_points, 5.0), sample_rate)
        return float(20 * np.log10(np.max(np.abs(h))))

    def apply(self, audio: AudioBuffer) -> AudioBuffer:
        sos = self.sos(audio.sample_rate)  # validate even when there is nothing to filter
        if audio.frames == 0 or not any(f.enabled for f in self.filters):
            return audio  # true bypass: same immutable buffer, bit-identical
        out = sosfilt(sos, audio.samples, axis=0)
        return AudioBuffer._wrap(out, audio.sample_rate)

    def is_stable(self, sample_rate: int) -> bool:
        """Always True for a chain that designs: design() refuses unstable
        sections. Kept as an explicit, cheap check for reports and tests."""
        return sos_problem(self.sos(sample_rate)) is None

    def export_biquads(
        self, sample_rate: int, convention: BiquadConvention = "standard"
    ) -> list[dict[str, float]]:
        """Biquad coefficients for a hardware/software DSP.

        standard  H(z) = (b0 + b1 z^-1 + b2 z^-2) / (1 + a1 z^-1 + a2 z^-2)
                  (SciPy, CamillaDSP "Free" biquads)
        minidsp   same, but a1 and a2 are sign-inverted, as miniDSP's
                  advanced biquad page expects
        Always check the target's rate and coefficient format before use.
        """
        if convention not in ("standard", "minidsp"):
            raise ValueError(f"Unknown convention {convention!r}")
        sign = -1.0 if convention == "minidsp" else 1.0
        return [
            {"b0": s[0], "b1": s[1], "b2": s[2], "a1": sign * s[4], "a2": sign * s[5]}
            for s in self.sos(sample_rate).tolist()
        ]

    def to_dict(self) -> dict:
        return {"name": self.name, "filters": [asdict(f) for f in _check_specs(self.filters)]}

    @classmethod
    def from_dict(cls, data: object) -> "FilterChain":
        """Build from untrusted data (a preset file, a request from the frontend).

        Every problem becomes a ValueError that says which filter is wrong.
        """
        if not isinstance(data, dict):
            raise ValueError(f"preset must be a JSON object, got {type(data).__name__}")
        unknown = set(data) - {"name", "filters"}
        if unknown:
            raise ValueError(f"unknown preset keys: {sorted(unknown)}")
        raw_filters = data.get("filters", [])
        if not isinstance(raw_filters, list):
            raise ValueError(f"'filters' must be a list, got {type(raw_filters).__name__}")
        specs = []
        for i, entry in enumerate(raw_filters):
            if not isinstance(entry, dict):
                raise ValueError(f"filter #{i} must be an object, got {type(entry).__name__}")
            unknown = set(entry) - set(SPEC_FIELDS)
            if unknown:
                raise ValueError(f"filter #{i}: unknown keys {sorted(unknown)}")
            missing = {"kind", "freq"} - set(entry)
            if missing:
                raise ValueError(f"filter #{i}: missing {sorted(missing)}")
            try:
                specs.append(FilterSpec(**entry))
            except ValueError as err:
                raise ValueError(f"filter #{i}: {err}") from err
        return cls(specs, name=data.get("name", ""))

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, allow_nan=False)

    @classmethod
    def from_json(cls, text: str) -> "FilterChain":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as err:
            raise ValueError(f"preset is not valid JSON: {err}") from err
        return cls.from_dict(data)

    def with_filter(self, index: int, **changes) -> "FilterChain":
        """Copy with one filter modified (handy for generating candidates)."""
        filters = list(self.filters)
        filters[index] = replace(filters[index], **changes)
        return FilterChain(filters, self.name)


@dataclass
class Crossover:
    """Two-way digital crossover. Electrical sum only: acoustic summation
    depends on the measured driver responses and their time alignment."""

    low: FilterChain
    high: FilterChain
    invert_high: bool

    def apply(self, audio: AudioBuffer) -> tuple[AudioBuffer, AudioBuffer]:
        low = self.low.apply(audio)
        high = self.high.apply(audio)
        if self.invert_high:
            high = AudioBuffer._wrap(-high.samples, high.sample_rate)
        return low, high

    def summed_response(self, freqs: np.ndarray, sample_rate: int) -> np.ndarray:
        sign = -1.0 if self.invert_high else 1.0
        return self.low.response(freqs, sample_rate) + sign * self.high.response(freqs, sample_rate)


def crossover(
    freq: float,
    order: int = 4,
    alignment: Literal["butterworth", "linkwitz_riley"] = "linkwitz_riley",
    low_extra: Iterable[FilterSpec] = (),
    high_extra: Iterable[FilterSpec] = (),
) -> Crossover:
    """Build a matched low/high pair.

    Orders 2 and 6 cancel at the crossover point unless the high way is
    inverted, so invert_high is set for them. Electrical sums at freq:
    LR2/4/6/8 flat (all-pass); Butterworth 1/3 flat; Butterworth 2/4 +3 dB.
    """
    lp = FilterSpec("lowpass", freq, order=order, alignment=alignment)
    hp = FilterSpec("highpass", freq, order=order, alignment=alignment)
    invert = order % 4 == 2
    return Crossover(
        low=FilterChain([lp, *low_extra], name="low"),
        high=FilterChain([hp, *high_extra], name="high"),
        invert_high=invert,
    )