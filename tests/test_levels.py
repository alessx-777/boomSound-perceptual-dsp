import json

import numpy as np
import pytest

from backend.dsp.audio_engine import AudioBuffer
from backend.dsp.filters import sos_problem
from backend.dsp.levels import (
    ABSOLUTE_GATE_LUFS, MATCH_TOLERANCE_DB, LevelMatchError, MatchReport, MAX_OVERSAMPLE, MIN_LOUDNESS_RATE, db_to_lin, integrated_loudness, k_weighting_sos,
    level_report, lin_to_db, match_levels, measure, normalize, peak_dbfs, rms_dbfs, true_peak,
    true_peak_dbtp,
)


def tone(freq=997.0, fs=48000, seconds=5.0, amp=1.0, channels=1, phase=0.0):
    t = np.arange(int(fs * seconds)) / fs
    x = amp * np.sin(2 * np.pi * freq * t + phase)
    return AudioBuffer(np.tile(x[:, None], (1, channels)), fs)


def test_basic_dbfs():
    buf = tone(amp=0.5)
    assert peak_dbfs(buf) == pytest.approx(-6.02, abs=0.01)
    assert rms_dbfs(buf) == pytest.approx(-9.03, abs=0.01)


def test_true_peak_catches_intersample_overs():
    # A sine at fs/4 sampled 45 degrees off its crest: samples read 0.707,
    # but the waveform between them reaches 1.0 (+3 dB hidden).
    buf = tone(freq=12000, phase=np.pi / 4, seconds=0.5)
    fade = np.ones(buf.frames)
    ramp = np.hanning(2 * 480)[:480]  # 10 ms fades: no onset overshoot
    fade[:480], fade[-480:] = ramp, ramp[::-1]
    buf = AudioBuffer(buf.samples * fade[:, None], buf.sample_rate)
    assert buf.peak == pytest.approx(np.sqrt(0.5), abs=1e-6)
    assert true_peak(buf) == pytest.approx(1.0, abs=0.01)


def test_k_weighting_matches_bs1770_48k_coefficients():
    sos = k_weighting_sos(48000)
    np.testing.assert_allclose(
        sos[0], [1.53512485958697, -2.69169618940638, 1.19839281085285,
                 1.0, -1.69065929318241, 0.73248077421585], atol=1e-8)
    np.testing.assert_allclose(sos[1][3:], [1.0, -1.99004745483398, 0.99007225036621], atol=1e-8)


def test_full_scale_997hz_sine_is_minus_3_lufs():
    assert integrated_loudness(tone(amp=1.0)) == pytest.approx(-3.01, abs=0.02)


def test_stereo_adds_3_db():
    assert integrated_loudness(tone(channels=2, amp=0.1)) - integrated_loudness(
        tone(channels=1, amp=0.1)) == pytest.approx(3.01, abs=0.02)


@pytest.mark.parametrize("fs", [44100, 48000, 96000])
def test_agrees_with_pyloudnorm(fs):
    pyln = pytest.importorskip("pyloudnorm")
    rng = np.random.default_rng(0)
    x = rng.standard_normal((fs * 6, 2)) * np.linspace(0.01, 0.3, fs * 6)[:, None]
    ours = integrated_loudness(AudioBuffer(x, fs))
    ref = pyln.Meter(fs).integrated_loudness(x)
    assert ours == pytest.approx(ref, abs=0.1)


def test_gating_ignores_silence():
    fs = 48000
    loud = tone(seconds=20.0, amp=0.5).samples
    padded = AudioBuffer(np.vstack([loud, np.zeros((fs * 10, 1))]), fs)
    assert integrated_loudness(padded) == pytest.approx(integrated_loudness(AudioBuffer(loud, fs)), abs=0.1)


def test_silence_and_too_short():
    assert integrated_loudness(AudioBuffer(np.zeros(48000), 48000)) == -np.inf
    with pytest.raises(ValueError):
        integrated_loudness(AudioBuffer(np.zeros(1000), 48000))


def test_normalize_hits_target():
    assert integrated_loudness(normalize(tone(amp=0.3), -23.0)) == pytest.approx(-23.0, abs=0.01)


def test_match_levels_equalises_and_respects_ceiling():
    a, b = tone(freq=60, amp=0.9), tone(freq=1000, amp=0.1)
    matched, report = match_levels([a, b], method="lufs", target_db=-6.0, ceiling_dbtp=-1.0)
    la, lb = (integrated_loudness(m) for m in matched)
    assert la == pytest.approx(lb, abs=0.01)
    assert max(true_peak_dbtp(m) for m in matched) <= -1.0 + 1e-6
    assert len(report.applied_gains_db) == 2


def test_rms_vs_lufs_disagree_on_bass():
    # Same RMS, but K-weighting rates the 40 Hz tone much quieter: this is
    # why the level-matching method must be chosen and declared.
    low, mid = tone(freq=40, amp=0.5), tone(freq=1000, amp=0.5)
    assert rms_dbfs(low) == pytest.approx(rms_dbfs(mid), abs=0.01)
    assert integrated_loudness(mid) - integrated_loudness(low) > 3.0


def test_level_report_is_json_ready():
    import json
    report = level_report(tone(amp=0.5))
    json.dumps(report)
    assert report["headroom_db"] == pytest.approx(6.02, abs=0.05)
    assert level_report(AudioBuffer(np.zeros(100), 48000))["lufs_integrated"] is None


# --- conversions -------------------------------------------------------------------

def test_conversions_roundtrip_scalars_and_arrays():
    assert lin_to_db(1.0) == 0.0 and lin_to_db(0.5) == pytest.approx(-6.0206, abs=1e-4)
    assert db_to_lin(-6.0206) == pytest.approx(0.5, abs=1e-5)
    values = np.array([0.001, 0.1, 1.0, 2.0])
    np.testing.assert_allclose(db_to_lin(lin_to_db(values)), values)
    assert isinstance(lin_to_db(np.float32(0.5)), float)
    assert lin_to_db(np.array([], dtype=float)).shape == (0,)


def test_silence_maps_to_minus_infinity_and_back():
    assert lin_to_db(0.0) == -np.inf and lin_to_db(0) == -np.inf
    assert db_to_lin(-np.inf) == 0.0


@pytest.mark.parametrize("value", [-1.0, np.nan, np.inf, [0.5, -0.1], True, "1", None, [True], 1 + 1j])
def test_lin_to_db_rejects_invalid_amplitudes(value):
    with pytest.raises(ValueError, match="value"):
        lin_to_db(value)


@pytest.mark.parametrize("value", [np.nan, np.inf, 1e6, 6000.1, True, "0", None, [0.0, np.nan]])
def test_db_to_lin_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="value_db"):
        db_to_lin(value)


def test_db_to_lin_upper_limit_is_finite():
    assert np.isfinite(db_to_lin(6000.0))


# --- type checks on every public function -----------------------------------------

@pytest.mark.parametrize("fn", [peak_dbfs, rms_dbfs, true_peak, true_peak_dbtp, integrated_loudness,
                                level_report, lambda a: measure(a, "rms"), lambda a: normalize(a, -23)])
@pytest.mark.parametrize("not_a_buffer", [np.zeros(48000), [0.0] * 10, None])
def test_functions_reject_non_buffers(fn, not_a_buffer):
    with pytest.raises(ValueError, match="AudioBuffer"):
        fn(not_a_buffer)


@pytest.mark.parametrize("method", ["LUFS", "dbfs", None, 1, ["lufs"]])
def test_unknown_methods_are_rejected_everywhere(method):
    for call in (lambda: measure(tone(seconds=1), method),
                 lambda: normalize(tone(seconds=1), -23, method),
                 lambda: match_levels([tone(seconds=1)], method=method)):
        with pytest.raises(ValueError, match="Unknown level method"):
            call()


# --- true peak -----------------------------------------------------------------------

@pytest.mark.parametrize("oversample", [True, 0, -4, 2.5, 4.0, MAX_OVERSAMPLE + 1, 10000, "4"])
def test_true_peak_rejects_bad_oversample(oversample):
    with pytest.raises(ValueError, match="oversample"):
        true_peak(tone(seconds=0.1), oversample=oversample)


def test_true_peak_oversample_one_is_sample_peak_and_never_below_it():
    buf = tone(freq=12000, phase=np.pi / 4, seconds=0.2, amp=0.5)
    assert true_peak(buf, oversample=1) == buf.peak
    for k in (2, 4, 8, MAX_OVERSAMPLE):
        assert true_peak(buf, oversample=k) >= buf.peak


def test_true_peak_empty_and_numpy_oversample():
    assert true_peak(AudioBuffer(np.zeros((0, 2)), 48000)) == 0.0
    assert true_peak(tone(seconds=0.1), oversample=np.int64(4)) > 0


# --- loudness: sample rate limits and stability -------------------------------------

@pytest.mark.parametrize("fs", [100, 1000, 3000, 8000, 22050, MIN_LOUDNESS_RATE - 1])
def test_loudness_refuses_rates_below_minimum(fs):
    with pytest.raises(ValueError, match="resample first"):
        k_weighting_sos(fs)
    with pytest.raises(ValueError, match="resample first"):
        integrated_loudness(AudioBuffer(np.ones(fs) * 0.1, fs))


@pytest.mark.parametrize("fs", [True, 0, -48000, 48000.0])
def test_k_weighting_rejects_bad_rates(fs):
    with pytest.raises(ValueError, match="sample_rate"):
        k_weighting_sos(fs)


@pytest.mark.parametrize("fs", [32000, 44100, 48000, 88200, 96000, 192000])
def test_k_weighting_is_stable_and_close_to_48k_reference(fs):
    from scipy.signal import sosfreqz
    sos = k_weighting_sos(fs)
    assert sos_problem(sos) is None
    freqs = np.array([20.0, 50.0, 100.0, 1000.0, 3000.0, 10000.0])
    freqs = freqs[freqs < 0.45 * fs]
    _, h = sosfreqz(sos, worN=freqs, fs=fs)
    _, ref = sosfreqz(k_weighting_sos(48000), worN=freqs, fs=48000)
    np.testing.assert_allclose(20 * np.log10(np.abs(h)), 20 * np.log10(np.abs(ref)), atol=0.05)


def test_loudness_at_the_minimum_rate_agrees_with_48k():
    a = integrated_loudness(tone(fs=MIN_LOUDNESS_RATE, amp=0.3, seconds=3))
    b = integrated_loudness(tone(fs=48000, amp=0.3, seconds=3))
    assert a == pytest.approx(b, abs=0.05)


def test_loudness_exactly_400_ms_and_error_mentions_duration():
    assert np.isfinite(integrated_loudness(tone(seconds=0.4)))
    with pytest.raises(ValueError, match="got 399 ms"):
        integrated_loudness(tone(seconds=0.399))


def test_loudness_below_absolute_gate_is_silence():
    assert integrated_loudness(tone(amp=1e-4, seconds=2)) == -np.inf  # about -83 LUFS


# --- normalize -----------------------------------------------------------------------

@pytest.mark.parametrize("target", [np.nan, np.inf, True, None, "-23", 0.1, 200, -121])
def test_normalize_rejects_bad_targets(target):
    with pytest.raises(ValueError, match="target_db"):
        normalize(tone(seconds=1), target)


@pytest.mark.parametrize("method, target", [("rms", -20.0), ("peak", -1.0), ("true_peak", -1.0)])
def test_normalize_every_method(method, target):
    assert measure(normalize(tone(seconds=1, amp=0.3), target, method), method) == pytest.approx(target, abs=1e-6)


def test_normalize_bounds_are_inclusive():
    assert peak_dbfs(normalize(tone(seconds=1), 0.0, "peak")) == pytest.approx(0.0, abs=1e-9)
    normalize(tone(seconds=1), -120.0, "peak")


# --- match_levels ----------------------------------------------------------------------

def test_match_rejects_mixed_formats_with_a_hint():
    with pytest.raises(ValueError, match="conform"):
        match_levels([tone(fs=44100, seconds=1), tone(fs=48000, seconds=1)])
    with pytest.raises(ValueError, match="1 ch.*2 ch"):
        match_levels([tone(channels=1, seconds=1), tone(channels=2, seconds=1)])


def test_match_accepts_generators_and_tuples():
    gen = (tone(amp=a, seconds=1) for a in (0.5, 0.2))
    _, report_gen = match_levels(gen)
    _, report_tuple = match_levels((tone(amp=0.5, seconds=1), tone(amp=0.2, seconds=1)))
    assert report_gen.applied_gains_db == pytest.approx(report_tuple.applied_gains_db)
    assert len(report_gen.applied_gains_db) == 2


def test_match_rejects_single_buffer_and_non_buffers():
    with pytest.raises(ValueError, match="list of AudioBuffer"):
        match_levels(tone(seconds=1))
    with pytest.raises(ValueError, match="candidate #1"):
        match_levels([tone(seconds=1), np.zeros(48000)])


def test_match_names_the_silent_candidate():
    with pytest.raises(ValueError, match=r"silent candidate\(s\) \[1\]"):
        match_levels([tone(seconds=1), AudioBuffer(np.zeros(48000), 48000)])


@pytest.mark.parametrize("ceiling", [np.nan, np.inf, True, "-1", 0.5, -61])
def test_match_rejects_bad_ceiling(ceiling):
    # NaN used to disable the ceiling silently (every comparison with NaN is False).
    with pytest.raises(ValueError, match="ceiling_dbtp"):
        match_levels([tone(seconds=1)], ceiling_dbtp=ceiling)


@pytest.mark.parametrize("target", [np.nan, True, 3.0])
def test_match_rejects_bad_target(target):
    with pytest.raises(ValueError, match="target_db"):
        match_levels([tone(seconds=1)], target_db=target)


def test_match_validates_arguments_even_with_no_candidates():
    with pytest.raises(ValueError):
        match_levels([], ceiling_dbtp=np.nan)
    assert match_levels([]) == ([], None)


def test_match_ceiling_none_disables_the_ceiling_explicitly():
    matched, _ = match_levels([tone(amp=1.0, seconds=1), tone(amp=0.1, seconds=1)],
                              method="rms", target_db=0.0, ceiling_dbtp=None)
    assert max(m.peak for m in matched) > 1.0  # allowed only because it was asked for


def test_match_single_candidate_and_quietest_sets_target():
    matched, report = match_levels([tone(amp=0.5, seconds=1)])
    assert report.applied_gains_db == (0.0,)
    _, report = match_levels([tone(amp=0.5, seconds=1), tone(amp=0.25, seconds=1)], method="rms")
    assert report.applied_gains_db[1] == 0.0
    assert report.applied_gains_db[0] == pytest.approx(-6.0206, abs=1e-3)


# --- report ------------------------------------------------------------------------------

def test_level_report_lufs_is_none_when_not_measurable():
    assert level_report(tone(seconds=0.1))["lufs_integrated"] is None             # too short
    assert level_report(AudioBuffer(np.ones(16000) * 0.1, 16000))["lufs_integrated"] is None  # low rate
    assert level_report(tone(seconds=0.4))["lufs_integrated"] is not None


def test_level_report_types_are_plain_floats():
    report = level_report(tone(seconds=1))
    assert all(type(v) is float for v in report.values())


def test_stability_guard_catches_unstable_k_weighting(monkeypatch):
    # Unreachable with the shipped minimum rate; this proves the guard works
    # if someone lowers MIN_LOUDNESS_RATE in the future.
    import backend.dsp.levels as levels_module
    monkeypatch.setattr(levels_module, "MIN_LOUDNESS_RATE", 1000)
    with pytest.raises(ValueError, match="K-weighting at 3000 Hz: unstable"):
        levels_module.k_weighting_sos(3000)


@pytest.mark.parametrize("method", ["lufs", "rms", "peak", "true_peak"])
def test_normalize_refuses_silence(method):
    with pytest.raises(ValueError, match="Cannot normalize silence"):
        normalize(AudioBuffer(np.zeros(48000), 48000), -23.0, method)


# --- verification after matching (gate effects) ----------------------------------

def _gated_quiet_signal(fs=48000):
    """Half the blocks near -64 LUFS, half near -72 (just under the absolute gate)."""
    t = np.arange(fs * 10) / fs
    env = np.where(t < 5, 0.00089, 0.00035)
    return AudioBuffer(env * np.sin(2 * np.pi * 997 * t), fs)


def test_lufs_does_not_scale_with_gain_near_the_gate():
    # The premise of the verification: L_final != L_initial + G here.
    from backend.dsp.audio_engine import apply_gain
    quiet = _gated_quiet_signal()
    gain = -23.0 - integrated_loudness(quiet)
    assert abs(integrated_loudness(apply_gain(quiet, gain)) - (-23.0)) > 1.0


def test_normalize_refuses_when_gating_moves_the_result():
    with pytest.raises(LevelMatchError, match="normalize missed the target"):
        normalize(_gated_quiet_signal(), -23.0)


def test_match_refuses_when_gating_moves_the_result():
    fs = 48000
    loud = AudioBuffer(0.14 * np.sin(2 * np.pi * 997 * np.arange(fs * 10) / fs), fs)
    with pytest.raises(LevelMatchError, match=r"#1: -25\.\d\d"):
        match_levels([loud, _gated_quiet_signal()], target_db=-23.0, ceiling_dbtp=None)


def test_level_match_error_is_a_value_error():
    assert issubclass(LevelMatchError, ValueError)


def test_rms_and_peak_matching_are_exact_even_for_quiet_signals():
    quiet = _gated_quiet_signal()
    for method in ("rms", "peak", "true_peak"):
        normalize(quiet, -20.0, method)  # gain scales these exactly: no error


@pytest.mark.parametrize("target", [ABSOLUTE_GATE_LUFS, -80.0, -120.0])
def test_lufs_targets_at_or_below_the_gate_are_refused(target):
    with pytest.raises(ValueError, match="absolute gate"):
        normalize(tone(seconds=1), target)
    with pytest.raises(ValueError, match="absolute gate"):
        match_levels([tone(seconds=1)], target_db=target)


def test_low_targets_remain_valid_for_amplitude_methods():
    assert rms_dbfs(normalize(tone(seconds=1), -100.0, "rms")) == pytest.approx(-100.0, abs=1e-6)


# --- same length -------------------------------------------------------------------

def test_match_rejects_different_lengths():
    with pytest.raises(ValueError, match="different lengths.*48000.*96000"):
        match_levels([tone(seconds=1), tone(seconds=2)])


# --- MatchReport ----------------------------------------------------------------------

def test_match_report_is_complete_and_consistent():
    a, b = tone(amp=0.9, seconds=2), tone(amp=0.2, seconds=2, freq=60)
    matched, report = match_levels([a, b], method="lufs", target_db=-6.0, ceiling_dbtp=-1.0)
    assert isinstance(report, MatchReport)
    assert report.method == "lufs" and report.requested_target_db == -6.0
    assert report.ceiling_dbtp == -1.0 and report.tolerance_db == MATCH_TOLERANCE_DB
    assert report.input_levels_db == pytest.approx((integrated_loudness(a), integrated_loudness(b)))
    # A full-scale-ish candidate at -6 LUFS would exceed -1 dBTP: a common cut is applied.
    assert report.common_attenuation_db > 0
    assert report.target_db == pytest.approx(-6.0 - report.common_attenuation_db)
    assert report.achieved_levels_db == pytest.approx((report.target_db,) * 2, abs=MATCH_TOLERANCE_DB)
    assert max(report.final_true_peaks_dbtp) == pytest.approx(-1.0, abs=1e-6)
    for level, gain, achieved in zip(report.input_levels_db, report.applied_gains_db, report.achieved_levels_db):
        assert level + gain == pytest.approx(achieved, abs=MATCH_TOLERANCE_DB)
    assert [true_peak_dbtp(m) for m in matched] == pytest.approx(list(report.final_true_peaks_dbtp))


def test_match_report_without_attenuation_and_default_target():
    _, report = match_levels([tone(amp=0.1, seconds=1), tone(amp=0.05, seconds=1)])
    assert report.requested_target_db is None and report.common_attenuation_db == 0.0
    assert report.target_db == pytest.approx(min(report.input_levels_db))


def test_match_report_is_frozen_and_json_ready():
    import dataclasses
    _, report = match_levels([tone(amp=0.3, seconds=1), tone(amp=0.1, seconds=1)])
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.target_db = 0.0
    data = report.to_dict()
    assert json.loads(json.dumps(data, allow_nan=False)) == data
    assert isinstance(data["applied_gains_db"], list)


def test_match_report_with_ceiling_disabled():
    _, report = match_levels([tone(amp=1.0, seconds=1), tone(amp=0.1, seconds=1)],
                             method="rms", target_db=0.0, ceiling_dbtp=None)
    assert report.ceiling_dbtp is None and report.common_attenuation_db == 0.0


def test_match_refuses_if_output_exceeds_ceiling(monkeypatch):
    # Defensive check: simulate a measurement mismatch on the output side.
    import backend.dsp.levels as levels_module
    real = levels_module.true_peak_dbtp
    calls = {"n": 0}

    def drifting(audio, oversample=4):
        calls["n"] += 1
        return real(audio, oversample) + (0.5 if calls["n"] > 2 else 0.0)

    monkeypatch.setattr(levels_module, "true_peak_dbtp", drifting)
    with pytest.raises(LevelMatchError, match="ceiling"):
        # rms target -3 dB puts a sine's peak at 0 dBTP, so the ceiling cut brings it to exactly -1;
        # the simulated +0.5 dB drift on the output must then be caught.
        match_levels([tone(amp=0.9, seconds=1), tone(amp=0.3, seconds=1)], method="rms",
                     target_db=-3.0, ceiling_dbtp=-1.0)


# --- headroom vs ceiling margin -------------------------------------------------------

def test_level_report_distinguishes_headroom_and_ceiling_margin():
    report = level_report(tone(amp=0.5, seconds=1))  # true peak about -6.02 dBTP
    assert report["headroom_db"] == pytest.approx(6.02, abs=0.05)
    assert report["ceiling_dbtp"] == -1.0
    assert report["ceiling_margin_db"] == pytest.approx(5.02, abs=0.05)
    over = level_report(tone(amp=0.95, seconds=1), ceiling_dbtp=-3.0)
    assert over["ceiling_margin_db"] < 0  # negative: above the ceiling


@pytest.mark.parametrize("ceiling", [np.nan, True, 0.5, None])
def test_level_report_rejects_bad_ceiling(ceiling):
    with pytest.raises(ValueError, match="ceiling_dbtp"):
        level_report(tone(seconds=1), ceiling_dbtp=ceiling)


# --- relative gate in isolation -----------------------------------------------------

def _two_level_signal(drop_db, fs=48000, seconds=10, amp=0.1):
    """A loud section followed by an equally long section drop_db quieter."""
    t = np.arange(fs * seconds) / fs
    s = np.sin(2 * np.pi * 997 * t)
    return amp * s, amp * 10 ** (-drop_db / 20) * s


@pytest.mark.parametrize("drop_db", [20.0, 30.0])
def test_relative_gate_excludes_a_quiet_section_above_the_absolute_gate(drop_db):
    loud, quiet = _two_level_signal(drop_db)
    fs = 48000
    l_loud = integrated_loudness(AudioBuffer(loud, fs))
    l_quiet = integrated_loudness(AudioBuffer(quiet, fs))
    l_whole = integrated_loudness(AudioBuffer(np.concatenate([loud, quiet]), fs))
    assert l_quiet > ABSOLUTE_GATE_LUFS + 10  # the absolute gate is not involved
    # Only the relative gate can remove the quiet half. Residual 0.07 dB comes
    # from the 3 blocks straddling the transition, which mix both levels.
    assert l_whole == pytest.approx(l_loud, abs=0.1)
    without_relative_gate = l_loud + 10 * np.log10((1 + 10 ** (-drop_db / 10)) / 2)
    assert l_whole - without_relative_gate > 2.5


def test_relative_gate_keeps_a_section_less_than_10_lu_below():
    # 9 dB below: inside the gate, so the result is the energy average of both halves.
    loud, quiet = _two_level_signal(9.0)
    fs = 48000
    l_loud = integrated_loudness(AudioBuffer(loud, fs))
    expected = l_loud + 10 * np.log10((1 + 10 ** (-9.0 / 10)) / 2)
    assert integrated_loudness(AudioBuffer(np.concatenate([loud, quiet]), fs)) == pytest.approx(expected, abs=0.01)


def test_relative_gate_agrees_with_pyloudnorm():
    pyln = pytest.importorskip("pyloudnorm")
    loud, quiet = _two_level_signal(20.0)
    x = np.concatenate([loud, quiet])
    # pyloudnorm approximates the K-weighting shelf (about 0.04 LU apart on this signal).
    assert integrated_loudness(AudioBuffer(x, 48000)) == pytest.approx(pyln.Meter(48000).integrated_loudness(x), abs=0.1)


# --- matching changes gain only -----------------------------------------------------

def _pink_noise(seconds=10, fs=48000, rms=0.1, seed=7, channels=1):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(channels):
        white = rng.standard_normal(fs * seconds)
        freqs = np.fft.rfftfreq(white.size, 1 / fs)
        spectrum = np.fft.rfft(white)
        spectrum[1:] /= np.sqrt(freqs[1:])  # -3 dB/octave
        spectrum[0] = 0.0
        pink = np.fft.irfft(spectrum, n=white.size)
        out.append(rms * pink / np.sqrt(np.mean(pink ** 2)))
    return AudioBuffer(np.column_stack(out), fs)


@pytest.mark.parametrize("method", ["lufs", "rms", "peak", "true_peak"])
def test_matching_only_scales_the_waveform(method):
    candidates = [_pink_noise(seconds=3, seed=s, channels=2, rms=r) for s, r in ((1, 0.2), (2, 0.05), (3, 0.1))]
    matched, report = match_levels(candidates, method=method, ceiling_dbtp=-1.0)
    for original, out, gain in zip(candidates, matched, report.applied_gains_db):
        assert out.samples.shape == original.samples.shape and out.sample_rate == original.sample_rate
        # Sample-for-sample a pure scale: no filtering, no dynamics, no shift.
        np.testing.assert_allclose(out.samples, original.samples * 10 ** (gain / 20), rtol=1e-12, atol=0)
        # The same property, stated as the user would check it by ear/eye:
        for ch in range(2):
            a, b = original.samples[:, ch], out.samples[:, ch]
            assert np.corrcoef(a, b)[0, 1] == pytest.approx(1.0, abs=1e-12)            # same shape
            spectrum_ratio = np.abs(np.fft.rfft(b)[1:]) / np.abs(np.fft.rfft(a)[1:])
            np.testing.assert_allclose(spectrum_ratio, 10 ** (gain / 20), rtol=1e-9)   # flat: no EQ
            lag = np.argmax(np.correlate(b[:4096], a[:4096], mode="full")) - 4095
            assert lag == 0                                                              # no delay


def test_normalize_only_scales_the_waveform():
    original = _pink_noise(seconds=3, channels=2)
    out = normalize(original, -30.0)
    gain = -30.0 - integrated_loudness(original)
    np.testing.assert_allclose(out.samples, original.samples * 10 ** (gain / 20), rtol=1e-12, atol=0)


# --- stereo in opposite phase ---------------------------------------------------------

def test_loudness_uses_channel_energy_not_the_algebraic_sum():
    x = 0.1 * np.sin(2 * np.pi * 997 * np.arange(48000 * 3) / 48000)
    anti = integrated_loudness(AudioBuffer(np.column_stack([x, -x]), 48000))
    same = integrated_loudness(AudioBuffer(np.column_stack([x, x]), 48000))
    mono = integrated_loudness(AudioBuffer(x, 48000))
    assert anti == pytest.approx(same, abs=1e-9)  # L + R = 0, yet not silence
    assert anti == pytest.approx(mono + 10 * np.log10(2), abs=1e-6)  # two channels of equal energy
    one_side = integrated_loudness(AudioBuffer(np.column_stack([x, np.zeros_like(x)]), 48000))
    assert one_side == pytest.approx(mono, abs=1e-9)


def test_opposite_phase_stereo_on_noise_and_against_pyloudnorm():
    pyln = pytest.importorskip("pyloudnorm")
    left = _pink_noise(seconds=5).samples[:, 0]
    stereo = np.column_stack([left, -left])
    ours = integrated_loudness(AudioBuffer(stereo, 48000))
    assert ours == pytest.approx(integrated_loudness(AudioBuffer(np.column_stack([left, left]), 48000)), abs=1e-9)
    assert ours == pytest.approx(pyln.Meter(48000).integrated_loudness(stereo), abs=0.1)


# --- RMS vs LUFS on a real bass boost (the project's use case) -------------------------

@pytest.mark.parametrize("boost_db, min_gap", [(6.0, 2.5), (9.0, 4.0), (12.0, 5.5)])
def test_rms_matching_penalises_a_bass_boost_more_than_lufs(boost_db, min_gap):
    from backend.dsp.filters import FilterChain, FilterSpec
    dry = _pink_noise()
    boosted = FilterChain([FilterSpec("low_shelf", 100, gain_db=boost_db)]).apply(dry)
    delta_rms = rms_dbfs(boosted) - rms_dbfs(dry)
    delta_lufs = integrated_loudness(boosted) - integrated_loudness(dry)
    assert delta_rms > 0 and delta_lufs > 0
    assert delta_rms - delta_lufs > min_gap  # e.g. +9 dB shelf: RMS +6.4 dB, LUFS +1.3 dB

    _, by_rms = match_levels([dry, boosted], method="rms", ceiling_dbtp=None)
    _, by_lufs = match_levels([dry, boosted], method="lufs", ceiling_dbtp=None)
    # The dry version is quieter in both metrics, so it sets the target and is untouched.
    assert by_rms.applied_gains_db[0] == 0.0 and by_lufs.applied_gains_db[0] == 0.0
    assert by_rms.applied_gains_db[1] == pytest.approx(-delta_rms, abs=1e-9)
    assert by_lufs.applied_gains_db[1] == pytest.approx(-delta_lufs, abs=1e-9)
    # In the A/B, the boosted candidate plays this much quieter under RMS matching:
    assert by_lufs.applied_gains_db[1] - by_rms.applied_gains_db[1] > min_gap


def test_the_gap_grows_with_the_amount_of_boost():
    from backend.dsp.filters import FilterChain, FilterSpec
    dry = _pink_noise()
    gaps = []
    for boost_db in (3.0, 6.0, 9.0, 12.0):
        boosted = FilterChain([FilterSpec("low_shelf", 100, gain_db=boost_db)]).apply(dry)
        gaps.append((rms_dbfs(boosted) - rms_dbfs(dry)) - (integrated_loudness(boosted) - integrated_loudness(dry)))
    assert all(b > a for a, b in zip(gaps, gaps[1:]))


def test_the_opposite_happens_for_a_presence_boost():
    # Control case: K-weighting adds ~4 dB above 2 kHz, so a treble boost raises
    # LUFS more than RMS. The weighting is frequency-dependent, not "anti-bass".
    from backend.dsp.filters import FilterChain, FilterSpec
    dry = _pink_noise()
    bright = FilterChain([FilterSpec("high_shelf", 3000, gain_db=9.0)]).apply(dry)
    assert integrated_loudness(bright) - integrated_loudness(dry) > rms_dbfs(bright) - rms_dbfs(dry)


@pytest.mark.parametrize("drop_db, kept", [(12.0, True), (14.0, False)])
def test_relative_gate_threshold_is_exactly_10_lu(drop_db, kept):
    # For two equal halves the gate sits at L_loud + 10*log10((1 + 10^(-d/10)) / 2) - 10:
    # d = 12 -> gate 12.77 dB below the loud half, so the quiet half (12 below) is kept;
    # d = 14 -> gate 12.85 dB below, so the quiet half (14 below) is dropped.
    # A gate at -8 or -12 LU would flip one of these two cases.
    loud, quiet = _two_level_signal(drop_db)
    fs = 48000
    l_loud = integrated_loudness(AudioBuffer(loud, fs))
    l_whole = integrated_loudness(AudioBuffer(np.concatenate([loud, quiet]), fs))
    if kept:
        assert l_whole == pytest.approx(l_loud + 10 * np.log10((1 + 10 ** (-drop_db / 10)) / 2), abs=0.02)
    else:
        assert l_whole == pytest.approx(l_loud, abs=0.1)