"""Level, loudness and headroom measurements for boomSound.

Integrated loudness follows ITU-R BS.1770-4 (K-weighting, 400 ms blocks with
75 % overlap, absolute gate at -70 LUFS, relative gate at -10 LU).

"True peak" here is a true-peak *estimate*: 4x polyphase oversampling with
SciPy's default interpolation filter. It follows the approach of BS.1770
Annex 2 but uses a different interpolator, so it is not a certified
measurement. It is never below the sample peak.

Because of the gates, LUFS does not scale exactly with gain: blocks near
-70 LUFS can cross the absolute gate when the signal is turned up or down.
normalize() and match_levels() therefore re-measure their output and raise
LevelMatchError instead of returning candidates that only look matched.

Level matching for bass comparisons is a methodological choice, not a detail:
K-weighting attenuates the low end, so LUFS matching treats a bass boost more
kindly than RMS matching does. Pick one method, justify it, and state it in
the report before running listening tests.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Literal

import numpy as np
from scipy.signal import resample_poly, sosfilt

from .audio_engine import AudioBuffer, _validate_rate, apply_gain
from .filters import _integer, _real, sos_problem

SILENCE_DB = -np.inf
LevelMethod = Literal["lufs", "rms", "peak", "true_peak"]
METHODS = ("lufs", "rms", "peak", "true_peak")

# Below 32 kHz the K-weighting shelf (1.68 kHz) is distorted by bilinear
# cramping (up to 0.7 dB at 6 kHz) and turns unstable under ~4 kHz. From
# 32 kHz up the deviation from the 48 kHz reference stays under 0.05 dB.
MIN_LOUDNESS_RATE = 32000
MAX_OVERSAMPLE = 16          # 4x is the BS.1770 recommendation; more only costs memory
MIN_TARGET_DB, MAX_TARGET_DB = -120.0, 0.0
MIN_CEILING_DB, MAX_CEILING_DB = -60.0, 0.0
MAX_DB_TO_LIN = 6000.0       # 10 ** (6000 / 20) is close to the float64 limit
ABSOLUTE_GATE_LUFS = -70.0
MATCH_TOLERANCE_DB = 0.01    # gains are exact for rms/peak; anything larger is a real mismatch


class LevelMatchError(ValueError):
    """The output does not reach the requested level (e.g. LUFS gating moved)."""


@dataclass(frozen=True)
class MatchReport:
    """Everything needed to reproduce and audit a level match."""

    method: str
    requested_target_db: float | None   # what the caller asked for (None = quietest)
    input_levels_db: tuple[float, ...]   # measured before matching
    target_db: float                     # level every candidate was matched to
    applied_gains_db: tuple[float, ...]  # total gain per candidate, attenuation included
    common_attenuation_db: float         # extra cut applied to all to respect the ceiling
    ceiling_dbtp: float | None
    achieved_levels_db: tuple[float, ...]       # re-measured after matching
    final_true_peaks_dbtp: tuple[float, ...]    # true-peak estimates after matching
    tolerance_db: float

    def to_dict(self) -> dict:
        """JSON-ready (tuples become lists; -inf never occurs in a valid report)."""
        return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}


def _check_buffer(audio: object, name: str = "audio") -> AudioBuffer:
    if not isinstance(audio, AudioBuffer):
        raise ValueError(f"{name} must be an AudioBuffer, got {type(audio).__name__}")
    return audio


def _check_method(method: object) -> str:
    if not isinstance(method, str) or method not in METHODS:
        raise ValueError(f"Unknown level method {method!r}; expected one of {METHODS}")
    return method


def _real_array(name: str, value: object) -> np.ndarray:
    """Numeric scalar or array; rejects bool, strings and None."""
    if isinstance(value, (bool, np.bool_, str, bytes)) or value is None:
        raise ValueError(f"{name} must be numeric, got {type(value).__name__} {value!r}")
    array = np.asarray(value)
    if array.dtype == bool or not np.issubdtype(array.dtype, np.number) or np.iscomplexobj(array):
        raise ValueError(f"{name} must be real numbers, got dtype {array.dtype}")
    return array.astype(np.float64)


def _as_output(out: np.ndarray) -> float | np.ndarray:
    return float(out) if out.ndim == 0 else out


def lin_to_db(value: float | np.ndarray) -> float | np.ndarray:
    """Amplitude (>= 0) to dB. Zero gives -inf, i.e. silence."""
    array = _real_array("value", value)
    if np.any(np.isnan(array)) or np.any(array < 0) or np.any(np.isinf(array)):
        raise ValueError("value must be a finite, non-negative amplitude")
    with np.errstate(divide="ignore"):
        return _as_output(20.0 * np.log10(array))


def db_to_lin(value_db: float | np.ndarray) -> float | np.ndarray:
    """dB to amplitude. -inf gives 0 (silence); NaN, +inf and overflow are refused."""
    array = _real_array("value_db", value_db)
    if np.any(np.isnan(array)) or np.any(array > MAX_DB_TO_LIN):
        raise ValueError(f"value_db must be a number not above {MAX_DB_TO_LIN} dB")
    return _as_output(10.0 ** (array / 20.0))


def peak_dbfs(audio: AudioBuffer) -> float:
    return lin_to_db(_check_buffer(audio).peak)


def rms_dbfs(audio: AudioBuffer) -> float:
    """RMS over all channels; a full-scale sine reads -3.01 dBFS."""
    return lin_to_db(_check_buffer(audio).rms)


def true_peak(audio: AudioBuffer, oversample: int = 4) -> float:
    """True-peak estimate (linear): polyphase oversampling, never below the sample peak.

    Not a certified BS.1770 meter: the interpolation filter is SciPy's default.
    """
    audio = _check_buffer(audio)
    oversample = _integer("oversample", oversample)
    if not 1 <= oversample <= MAX_OVERSAMPLE:
        raise ValueError(f"oversample must be between 1 and {MAX_OVERSAMPLE}, got {oversample}")
    if not audio.samples.size:
        return 0.0
    if oversample == 1:
        return audio.peak
    up = resample_poly(audio.samples, oversample, 1, axis=0)
    return float(max(np.max(np.abs(up)), audio.peak))


def true_peak_dbtp(audio: AudioBuffer, oversample: int = 4) -> float:
    return lin_to_db(true_peak(audio, oversample))


def k_weighting_sos(sample_rate: int) -> np.ndarray:
    """BS.1770 K-weighting (shelf + RLB high-pass) for rates >= MIN_LOUDNESS_RATE."""
    sample_rate = _validate_rate(sample_rate)
    if sample_rate < MIN_LOUDNESS_RATE:
        raise ValueError(
            f"BS.1770 loudness needs at least {MIN_LOUDNESS_RATE} Hz (got {sample_rate} Hz); "
            "resample first, e.g. conform(audio, 48000, channels)"
        )
    # Analog prototypes re-derived for any rate (same method as libebur128);
    # at 48 kHz this reproduces the coefficient tables of the standard.
    fs = float(sample_rate)

    # Stage 1: high shelf, about +4 dB above ~1.7 kHz (acoustic effect of the head).
    f0, gain_db, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = np.tan(np.pi * f0 / fs)
    vh = 10.0 ** (gain_db / 20.0)
    vb = vh ** 0.4996667741545416
    a0 = 1.0 + k / q + k * k
    stage1 = np.array([
        (vh + vb * k / q + k * k) / a0,
        2.0 * (k * k - vh) / a0,
        (vh - vb * k / q + k * k) / a0,
        1.0,
        2.0 * (k * k - 1.0) / a0,
        (1.0 - k / q + k * k) / a0,
    ])

    # Stage 2: RLB high-pass at ~38 Hz, numerator [1, -2, 1] as in the standard.
    f0, q = 38.13547087602444, 0.5003270373238773
    k = np.tan(np.pi * f0 / fs)
    a0 = 1.0 + k / q + k * k
    stage2 = np.array([1.0, -2.0, 1.0, 1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0])

    sos = np.vstack([stage1, stage2])
    problem = sos_problem(sos)
    if problem:  # cannot happen above MIN_LOUDNESS_RATE; guard against future edits
        raise ValueError(f"K-weighting at {sample_rate} Hz: {problem}")
    return sos


def integrated_loudness(audio: AudioBuffer) -> float:
    """Gated integrated loudness in LUFS (mono and stereo, unit channel weights).

    Returns -inf when every block is below the -70 LUFS absolute gate.
    """
    audio = _check_buffer(audio)
    fs = audio.sample_rate
    sos = k_weighting_sos(fs)  # validates the rate first
    block = int(round(0.4 * fs))
    hop = int(round(0.1 * fs))
    if audio.frames < block:
        raise ValueError(
            f"Integrated loudness needs at least 400 ms of audio, got {audio.duration * 1000:.0f} ms"
        )

    weighted = sosfilt(sos, audio.samples, axis=0)
    n_blocks = 1 + (audio.frames - block) // hop
    # Mean square per block and channel, via cumulative sums (fast on long files).
    csum = np.vstack([np.zeros((1, audio.channels)), np.cumsum(weighted ** 2, axis=0)])
    starts = np.arange(n_blocks) * hop
    z = (csum[starts + block] - csum[starts]) / block
    power = np.maximum(z.sum(axis=1), 0.0)  # channel weights G_i = 1; clamp cumsum rounding

    with np.errstate(divide="ignore"):
        block_lufs = -0.691 + 10.0 * np.log10(power)

    gated = power[block_lufs > -70.0]
    if not gated.size:
        return SILENCE_DB
    relative_gate = -0.691 + 10.0 * np.log10(gated.mean()) - 10.0
    gated = power[(block_lufs > -70.0) & (block_lufs > relative_gate)]
    return float(-0.691 + 10.0 * np.log10(gated.mean()))


def measure(audio: AudioBuffer, method: LevelMethod) -> float:
    audio = _check_buffer(audio)
    method = _check_method(method)
    if method == "lufs":
        return integrated_loudness(audio)
    if method == "rms":
        return rms_dbfs(audio)
    if method == "peak":
        return peak_dbfs(audio)
    return true_peak_dbtp(audio)


def _check_target(target_db: object, method: str) -> float:
    target_db = _real("target_db", target_db, MIN_TARGET_DB, MAX_TARGET_DB)
    if method == "lufs" and target_db <= ABSOLUTE_GATE_LUFS:
        raise ValueError(
            f"target_db {target_db} LUFS is at or below the {ABSOLUTE_GATE_LUFS} LUFS absolute gate: "
            "the result would measure as silence"
        )
    return target_db


def normalize(audio: AudioBuffer, target_db: float, method: LevelMethod = "lufs") -> AudioBuffer:
    """Gain the audio so that `method` reads `target_db`, verified on the output.

    Targets: -120..0 dB, and above -70 LUFS for method="lufs". Raises
    LevelMatchError if the output misses the target by more than
    MATCH_TOLERANCE_DB (possible with LUFS when blocks cross the gate).
    """
    method = _check_method(method)
    target_db = _check_target(target_db, method)
    level = measure(audio, method)
    if not np.isfinite(level):
        raise ValueError("Cannot normalize silence")
    out = apply_gain(audio, target_db - level)
    achieved = measure(out, method)
    if not abs(achieved - target_db) <= MATCH_TOLERANCE_DB:
        raise LevelMatchError(
            f"normalize missed the target: {achieved:.2f} instead of {target_db:.2f} ({method}); "
            "with LUFS this happens when blocks cross the -70 LUFS absolute gate"
        )
    return out


def match_levels(
    buffers: Iterable[AudioBuffer],
    method: LevelMethod = "lufs",
    target_db: float | None = None,
    ceiling_dbtp: float | None = -1.0,
) -> tuple[list[AudioBuffer], MatchReport | None]:
    """Bring every candidate to the same level for a fair A/B, and prove it.

    Candidates must share sample rate, channel count and length (use
    conform() and process the same excerpt): a mono and a stereo version of
    the same audio differ by 3 LU for reasons unrelated to the processing.

    Without target_db the quietest candidate sets the target, so nothing is
    turned up. If any matched candidate would exceed ceiling_dbtp, all of them
    are lowered by the same amount: relative levels stay matched and no one
    gets clipped. ceiling_dbtp=None disables the ceiling explicitly.

    The output is re-measured. If any candidate misses the common level by
    more than MATCH_TOLERANCE_DB, or exceeds the ceiling, LevelMatchError is
    raised rather than returning candidates that only look equivalent.

    Returns (matched buffers, MatchReport); the report is None for no input.
    """
    method = _check_method(method)
    if isinstance(buffers, AudioBuffer):
        raise ValueError("buffers must be a list of AudioBuffer, not a single buffer")
    buffers = [_check_buffer(b, f"candidate #{i}") for i, b in enumerate(buffers)]
    requested = None if target_db is None else _check_target(target_db, method)
    if ceiling_dbtp is not None:
        ceiling_dbtp = _real("ceiling_dbtp", ceiling_dbtp, MIN_CEILING_DB, MAX_CEILING_DB)
    if not buffers:
        return [], None

    formats = {(b.sample_rate, b.channels) for b in buffers}
    if len(formats) > 1:
        found = ", ".join(f"{rate} Hz/{ch} ch" for rate, ch in sorted(formats))
        raise ValueError(f"candidates have different formats ({found}); conform() them first")
    lengths = sorted({b.frames for b in buffers})
    if len(lengths) > 1:
        raise ValueError(
            f"candidates have different lengths ({', '.join(map(str, lengths))} samples); "
            "compare processed versions of the same excerpt"
        )

    levels = np.array([measure(b, method) for b in buffers])
    silent = np.flatnonzero(~np.isfinite(levels))
    if silent.size:
        raise ValueError(f"Cannot level-match silent candidate(s) {silent.tolist()}")
    target = float(levels.min()) if requested is None else requested
    gains = target - levels

    attenuation = 0.0
    if ceiling_dbtp is not None:
        peaks = np.array([true_peak_dbtp(b) for b in buffers]) + gains
        overshoot = float(peaks.max() - ceiling_dbtp)
        if overshoot > 0:
            attenuation = overshoot
            gains = gains - overshoot

    matched = [apply_gain(b, float(g)) for b, g in zip(buffers, gains)]

    # Verify on the actual output instead of trusting L_final = L_initial + G.
    final_target = target - attenuation
    achieved = np.array([measure(m, method) for m in matched])
    final_peaks = np.array([true_peak_dbtp(m) for m in matched])
    misses = np.flatnonzero(~(np.abs(achieved - final_target) <= MATCH_TOLERANCE_DB))
    if misses.size:
        detail = ", ".join(f"#{i}: {achieved[i]:.2f}" for i in misses)
        raise LevelMatchError(
            f"level match failed ({method}): expected {final_target:.2f} for every candidate, got {detail}; "
            "with LUFS this happens when blocks cross the -70 LUFS absolute gate"
        )
    if ceiling_dbtp is not None and np.any(final_peaks > ceiling_dbtp + MATCH_TOLERANCE_DB):
        raise LevelMatchError(f"true-peak estimate above the {ceiling_dbtp} dBTP ceiling after matching")

    report = MatchReport(
        method=method,
        requested_target_db=requested,
        input_levels_db=tuple(float(x) for x in levels),
        target_db=float(final_target),
        applied_gains_db=tuple(float(g) for g in gains),
        common_attenuation_db=float(attenuation),
        ceiling_dbtp=ceiling_dbtp,
        achieved_levels_db=tuple(float(x) for x in achieved),
        final_true_peaks_dbtp=tuple(float(x) for x in final_peaks),
        tolerance_db=MATCH_TOLERANCE_DB,
    )
    return matched, report


def level_report(audio: AudioBuffer, ceiling_dbtp: float = -1.0) -> dict[str, float | None]:
    """JSON-ready summary for the frontend headroom panel.

    headroom_db        margin to 0 dBTP (true-peak estimate)
    ceiling_margin_db  margin to the operating ceiling; negative means over it

    Values that do not exist (silence, audio shorter than 400 ms or below
    MIN_LOUDNESS_RATE for LUFS) are None, which serialises to null.
    """
    audio = _check_buffer(audio)
    ceiling_dbtp = _real("ceiling_dbtp", ceiling_dbtp, MIN_CEILING_DB, MAX_CEILING_DB)
    peak = peak_dbfs(audio)
    tp = true_peak_dbtp(audio)
    rms = rms_dbfs(audio)
    lufs = None
    if audio.sample_rate >= MIN_LOUDNESS_RATE and audio.frames >= int(round(0.4 * audio.sample_rate)):
        lufs = integrated_loudness(audio)

    def clean(x: float | None) -> float | None:
        return None if x is None or not np.isfinite(x) else round(float(x), 2)

    return {
        "peak_dbfs": clean(peak),
        "true_peak_dbtp": clean(tp),
        "rms_dbfs": clean(rms),
        "lufs_integrated": clean(lufs),
        "crest_factor_db": clean(peak - rms) if np.isfinite(rms) else None,
        "headroom_db": clean(-tp),
        "ceiling_dbtp": ceiling_dbtp,
        "ceiling_margin_db": clean(ceiling_dbtp - tp),
    }