import dataclasses
import json

import numpy as np
import pytest

from backend.dsp.audio_engine import AudioBuffer
from backend.dsp.filters import FilterChain, FilterSpec
from backend.dsp.levels import lin_to_db
from backend.dsp.virtual_bass import (
    LATENCY_MODES, NLD_KINDS, NORMALISED_CLIP, VirtualBassReport, VirtualBassSpec, _chains,
    generate_harmonics, path_offset_samples, virtual_bass,
)
from signal_helpers import (
    FS, advance, kick_track, level_at, off_series_db, pink_noise, rel_db, sine, tones,
)

CUTOFFS = [60.0, 80.0, 100.0, 120.0]   # the speaker is not chosen yet
LR4_HP = dict(order=4, alignment="linkwitz_riley")


# --- harmonic content ------------------------------------------------------------

@pytest.mark.parametrize("cutoff", CUTOFFS)
def test_full_wave_makes_only_even_harmonics(cutoff):
    f0 = 0.6 * cutoff
    h = generate_harmonics(sine(f0), VirtualBassSpec(cutoff_hz=cutoff, nld="full_wave"))[1].samples[:, 0]
    second = level_at(h, 2 * f0)
    assert rel_db(level_at(h, f0), second) < -90
    assert rel_db(level_at(h, 3 * f0), second) < -90


@pytest.mark.parametrize("cutoff", CUTOFFS)
def test_arctan_makes_only_odd_harmonics_and_no_fundamental(cutoff):
    f0 = 0.6 * cutoff
    h = generate_harmonics(sine(f0), VirtualBassSpec(cutoff_hz=cutoff, nld="arctan"))[1].samples[:, 0]
    third = level_at(h, 3 * f0)
    assert rel_db(level_at(h, f0), third) < -90
    assert rel_db(level_at(h, 2 * f0), third) < -90


def test_mixed_has_both_and_balance_moves_between_them():
    ratios = []
    for b in (0.25, 0.5, 0.75):
        h = generate_harmonics(sine(48), VirtualBassSpec(nld="mixed", harmonic_balance=b))[1].samples[:, 0]
        ratios.append(rel_db(level_at(h, 96), level_at(h, 144)))
    assert ratios[0] > ratios[1] > ratios[2]  # more balance, more odd


@pytest.mark.parametrize("balance", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_mixed_keeps_calibrated_energy_for_every_balance(balance):
    spec = VirtualBassSpec(cutoff_hz=40, bass_min_hz=10, upper_hz=2000, nld="mixed",
                           harmonic_balance=balance, harmonics_gain_db=0)
    bass, harm = generate_harmonics(sine(60, seconds=3), spec)
    assert rel_db(harm.samples[FS:, 0].std(), bass.samples[FS:, 0].std()) == pytest.approx(0.0, abs=0.3)


@pytest.mark.parametrize("gain", [-12.0, 6.0, 24.0])
def test_harmonics_gain_is_exact(gain):
    base = generate_harmonics(sine(48), VirtualBassSpec(harmonics_gain_db=0))[1].rms
    moved = generate_harmonics(sine(48), VirtualBassSpec(harmonics_gain_db=gain))[1].rms
    assert rel_db(moved, base) == pytest.approx(gain, abs=1e-9)


# --- dry path ----------------------------------------------------------------------

@pytest.mark.parametrize("nld", NLD_KINDS)
@pytest.mark.parametrize("cutoff", CUTOFFS)
def test_output_spares_the_woofer(nld, cutoff):
    # At 0.6 x cutoff the fundamental leaves only through the LR4 skirt: r^4 / (1 + r^4).
    f0 = 0.6 * cutoff
    x = sine(f0)
    out, _ = virtual_bass(x, VirtualBassSpec(cutoff_hz=cutoff, nld=nld))
    expected = 20 * np.log10(0.6 ** 4 / (1 + 0.6 ** 4))
    assert rel_db(level_at(out.samples[:, 0], f0), level_at(x.samples[:, 0], f0)) == pytest.approx(expected, abs=0.3)


def test_keeping_the_dry_bass_leaves_the_fundamental():
    x = sine(48)
    out, _ = virtual_bass(x, VirtualBassSpec(highpass_dry=False))
    assert rel_db(level_at(out.samples[:, 0], 48), level_at(x.samples[:, 0], 48)) == pytest.approx(0.0, abs=0.5)


def test_bass_min_keeps_rumble_and_dc_out_of_the_nld():
    t = np.arange(FS * 3) / FS
    x = AudioBuffer(0.3 * np.sin(2 * np.pi * 8 * t) + 0.2, FS)
    loose = generate_harmonics(x, VirtualBassSpec(nld="full_wave", bass_min_hz=5))[1].samples[FS:].std()
    tight = generate_harmonics(x, VirtualBassSpec(nld="full_wave", bass_min_hz=20))[1].samples[FS:].std()
    assert rel_db(tight, loose) < -20   # measured -32 dB


# --- aliasing (exact measurement: whole cycles, window clear of the ends) ----------

def test_full_wave_aliasing_drops_with_oversampling():
    # f0 that does not divide fs, or aliases land on harmonics and hide.
    x = sine(211.7, amp=0.99, seconds=12)
    spec = dict(cutoff_hz=250, upper_hz=2000, nld="full_wave")
    a1 = off_series_db(generate_harmonics(x, VirtualBassSpec(oversample=1, **spec))[1].samples[:, 0], (211.7,), FS, 11 * FS)
    a2 = off_series_db(generate_harmonics(x, VirtualBassSpec(oversample=2, **spec))[1].samples[:, 0], (211.7,), FS, 11 * FS)
    assert a1 > -80            # measured -74.6 dB: real aliasing at 1x
    assert a2 < a1 - 10        # about 12 dB per doubling
    assert a2 < -84


def test_arctan_does_not_alias_measurably():
    x = sine(211.7, amp=0.99, seconds=12)
    h = generate_harmonics(x, VirtualBassSpec(cutoff_hz=250, upper_hz=2000, nld="arctan", oversample=1))[1]
    assert off_series_db(h.samples[:, 0], (211.7,), FS, 11 * FS) < -100


# --- level behaviour ------------------------------------------------------------------

@pytest.mark.parametrize("nld", NLD_KINDS)
def test_harmonic_level_follows_the_bass_over_60_db(nld):
    spec = VirtualBassSpec(nld=nld)
    levels = [lin_to_db(generate_harmonics(sine(48, amp=a), spec)[1].rms) for a in (1.0, 0.1, 0.01, 0.001)]
    np.testing.assert_allclose(np.diff(levels), -20.0, atol=0.05)


def test_without_envelope_arctan_passes_fundamental_at_low_level():
    # Documented: envelope_enabled=False is for comparison only.
    _, on = virtual_bass(sine(47.3, amp=0.1, seconds=3), VirtualBassSpec(nld="arctan"))
    _, off = virtual_bass(sine(47.3, amp=0.1, seconds=3), VirtualBassSpec(nld="arctan", envelope_enabled=False))
    assert on.linear_residual_db < -40 and off.linear_residual_db > -3


@pytest.mark.parametrize("level_dbfs, low, high", [(-75, -0.1, 0.1), (-85, -6.0, -1.0), (-95, None, -100)])
def test_activity_floor_fades_softly(level_dbfs, low, high):
    def rel(level):
        a = 10 ** (level / 20) * np.sqrt(2)   # envelope = level dBFS
        h = generate_harmonics(sine(47.3, amp=a, seconds=3), VirtualBassSpec())[1].samples[FS:, 0]
        return 20 * np.log10(max(h.std(), 1e-300)) - level
    drop = rel(level_dbfs) - rel(-60)
    assert drop <= high and (low is None or drop >= low)


def test_clipping_is_rare_on_a_kick():
    kick, _ = kick_track()
    _, report = virtual_bass(kick, VirtualBassSpec())
    assert report.clipped_fraction < 1e-3   # measured 1e-4
    assert NORMALISED_CLIP == 4.0


# --- silence, empty, short, format ----------------------------------------------------

@pytest.mark.parametrize("nld", NLD_KINDS)
def test_silence_in_silence_out(nld):
    out, report = virtual_bass(AudioBuffer(np.zeros((FS, 2)), FS), VirtualBassSpec(nld=nld))
    assert np.all(out.samples == 0.0)
    assert report.bass_band_rms_dbfs is None and report.harmonics_rms_dbfs is None


@pytest.mark.parametrize("mode", LATENCY_MODES)
def test_empty_input(mode):
    out, report = virtual_bass(AudioBuffer(np.zeros((0, 2)), FS), VirtualBassSpec(latency_mode=mode))
    assert out.frames == 0 and report.added_latency_samples == 0 and report.output_frames == 0


@pytest.mark.parametrize("n", [1, 2, 15, 16, 17, 100])
@pytest.mark.parametrize("mode", LATENCY_MODES)
def test_short_buffers_are_defined(n, mode):
    x = AudioBuffer(np.random.default_rng(n).standard_normal((n, 2)) * 0.3, FS)
    out, report = virtual_bass(x, VirtualBassSpec(latency_mode=mode))
    assert np.all(np.isfinite(out.samples))
    assert out.frames == n + report.added_latency_samples


@pytest.mark.parametrize("fs", [44100, 48000, 96000])
def test_offline_keeps_format_and_length(fs):
    x = pink_noise(seconds=1, fs=fs, channels=2)
    out, report = virtual_bass(x, VirtualBassSpec())
    assert (out.frames, out.channels, out.sample_rate) == (x.frames, 2, fs)
    assert report.added_latency_samples == 0


def test_delayed_dry_keeps_the_tail():
    x = pink_noise(seconds=1)
    out, report = virtual_bass(x, VirtualBassSpec(latency_mode="delayed_dry"))
    shift = report.path_offset_samples
    assert out.frames == x.frames + shift and report.added_latency_samples == shift
    dry = FilterChain([FilterSpec("highpass", 80, **LR4_HP)]).apply(x).samples[:, 0]
    harm = generate_harmonics(AudioBuffer(np.concatenate([x.samples[:, 0], np.zeros(shift)]), FS),
                              VirtualBassSpec())[1].samples[:, 0]
    np.testing.assert_allclose(out.samples[-1, 0], dry[-1] + harm[-1], atol=1e-12)  # last dry sample kept


# --- structure and timing ----------------------------------------------------------------

@pytest.mark.parametrize("with_boost", [False, True])
@pytest.mark.parametrize("highpass_dry", [True, False])
def test_offline_output_is_dry_plus_advanced_harmonics(with_boost, highpass_dry):
    x = pink_noise(seconds=1, channels=2)
    spec = VirtualBassSpec(cutoff_hz=90, nld="arctan", highpass_dry=highpass_dry)
    boost = FilterChain([FilterSpec("low_shelf", 150, gain_db=4)]) if with_boost else None
    out, report = virtual_bass(x, spec, boost)
    shift = report.path_offset_samples
    dry = FilterChain([FilterSpec("highpass", 90, **LR4_HP)]).apply(x) if highpass_dry else x
    if boost is not None:
        dry = boost.apply(dry)
    padded = AudioBuffer(np.vstack([x.samples, np.zeros((shift, 2))]), FS)
    harm = generate_harmonics(padded, spec)[1].samples[shift: shift + x.frames]
    np.testing.assert_allclose(out.samples, dry.samples + harm, rtol=0, atol=1e-12)


def _best_lag(a, ref, max_lag=900):
    errors = [np.mean((a[FS // 4:] - ref[FS // 4 - k: FS // 4 - k + a.size - FS // 4]) ** 2) for k in range(max_lag)]
    return int(np.argmin(errors)), min(errors)


def test_dry_path_timing_in_both_modes():
    # Noise above 1 kHz has no bass and no period (a sine would make the lag ambiguous).
    rng = np.random.default_rng(12)
    x = FilterChain([FilterSpec("highpass", 1000, order=8)]).apply(AudioBuffer(rng.standard_normal(FS) * 0.1, FS))
    ref = FilterChain([FilterSpec("highpass", 80, **LR4_HP)]).apply(x).samples[:, 0]
    out, _ = virtual_bass(x, VirtualBassSpec(latency_mode="offline"))
    assert _best_lag(out.samples[:, 0], ref)[0] == 0
    out, report = virtual_bass(x, VirtualBassSpec(latency_mode="delayed_dry"))
    lag, err = _best_lag(out.samples[: x.frames, 0], ref)
    assert lag == report.path_offset_samples and err < 1e-12


@pytest.mark.parametrize("nld, orders", [("full_wave", [(2, 1.0)]), ("arctan", [(3, 1.0)]),
                                         ("mixed", [(2, 0.5), (3, 0.5)])])
def test_path_offset_matches_group_delays(nld, orders):
    spec = VirtualBassSpec(nld=nld)
    chains, f0 = _chains(spec), spec.reference_f0_hz
    ms = 0.0
    for k, weight in orders:
        ms += weight * (chains["split_low"].group_delay_ms(np.array([f0]), FS)[0]
                        + chains["band"].group_delay_ms(np.array([k * f0]), FS)[0]
                        - chains["split_high"].group_delay_ms(np.array([k * f0]), FS)[0])
    assert path_offset_samples(spec, FS) == round(ms * FS / 1000)


def test_boost_group_delay_shortens_the_offset_exactly():
    spec = VirtualBassSpec(nld="full_wave")
    boost = FilterChain([FilterSpec("low_shelf", 150, gain_db=6)])
    f2 = 2 * spec.reference_f0_hz
    expected = path_offset_samples(spec, FS) - boost.group_delay_ms(np.array([f2]), FS)[0] * FS / 1000
    assert path_offset_samples(spec, FS, boost) == pytest.approx(expected, abs=1)
    assert path_offset_samples(spec, FS, boost) < path_offset_samples(spec, FS)


def test_alignment_none_and_offset_shrinks_with_cutoff():
    assert path_offset_samples(VirtualBassSpec(alignment="none"), FS) == 0
    offsets = [path_offset_samples(VirtualBassSpec(cutoff_hz=c), FS) for c in CUTOFFS]
    assert all(b < a for a, b in zip(offsets, offsets[1:]))


# --- stereo ----------------------------------------------------------------------------------

def test_left_channel_never_leaks_into_right():
    left = pink_noise(seconds=1).samples[:, 0]
    x = AudioBuffer(np.column_stack([left, np.zeros_like(left)]), FS)
    for nld in NLD_KINDS:
        out, _ = virtual_bass(x, VirtualBassSpec(nld=nld))
        assert np.all(out.samples[:, 1] == 0.0)


def test_stereo_link_changes_timbre_of_the_quieter_channel_only():
    x = sine(47.3, seconds=3).samples[:, 0]
    st = AudioBuffer(np.column_stack([x, 0.5 * x]), FS)
    ratio = {}
    for link in (False, True):
        h = generate_harmonics(st, VirtualBassSpec(nld="arctan", stereo_link=link))[1].samples
        ratio[link] = (rel_db(level_at(h[:, 1], 5 * 47.3), level_at(h[:, 1], 3 * 47.3)),
                       rel_db(level_at(h[:, 0], 5 * 47.3), level_at(h[:, 0], 3 * 47.3)))
    assert ratio[True][1] == pytest.approx(ratio[False][1], abs=0.1)   # louder channel unchanged
    assert ratio[True][0] < ratio[False][0] - 3                        # quieter: fewer high harmonics


def test_linear_residual_is_per_channel():
    x = sine(47.3, seconds=2).samples[:, 0]
    mono = virtual_bass(AudioBuffer(x, FS), VirtualBassSpec(nld="arctan"))[1].linear_residual_db
    one_side = virtual_bass(AudioBuffer(np.column_stack([x, np.zeros_like(x)]), FS), VirtualBassSpec(nld="arctan"))[1]
    opposite = virtual_bass(AudioBuffer(np.column_stack([x, -0.3 * x]), FS), VirtualBassSpec(nld="arctan"))[1]
    assert one_side.linear_residual_db == pytest.approx(mono, abs=0.01)
    assert opposite.linear_residual_db == pytest.approx(mono, abs=0.01)


# --- known limit: intermodulation ---------------------------------------------------------------

def test_two_equal_tones_are_mostly_intermodulation():
    # The limit that motivated spectral_bass.py (documented, measured -0.2 dB).
    x = tones((35.0, 52.5), (0.3, 0.3), seconds=12)
    h = generate_harmonics(x, VirtualBassSpec(harmonics_gain_db=0))[1].samples[:, 0]
    assert off_series_db(h, (35.0, 52.5), FS, 11 * FS) > -3


# --- bypass, presets, report, validation --------------------------------------------------------

def test_bypass_is_exact_and_first():
    x = sine(48)
    out, report = virtual_bass(x, VirtualBassSpec(enabled=False))
    assert out is x and report.bypassed and report.path_offset_samples == 0
    bass, harm = generate_harmonics(x, VirtualBassSpec(enabled=False))
    assert np.all(bass.samples == 0) and np.all(harm.samples == 0)


def test_presets_keep_auto_values():
    spec = VirtualBassSpec()
    data = spec.to_dict()
    assert data["upper_hz"] is None and data["alignment_f0_hz"] is None
    data["cutoff_hz"] = 100.0
    moved = VirtualBassSpec.from_dict(json.loads(json.dumps(data)))
    assert moved.band_upper_hz == 400.0 and moved.reference_f0_hz == pytest.approx(np.sqrt(2000))
    assert VirtualBassSpec.from_dict(spec.to_dict()) == spec


def test_report_is_consistent_and_json_ready():
    x = sine(48)
    spec = VirtualBassSpec(nld="arctan", harmonics_gain_db=3)
    out, report = virtual_bass(x, spec)
    assert isinstance(report, VirtualBassReport) and report.spec == spec.to_dict()
    assert report.output_frames == out.frames and report.input_frames == x.frames
    assert 0.9 < report.active_fraction <= 1.0
    data = report.to_dict()
    assert json.loads(json.dumps(data, allow_nan=False)) == data


def test_deterministic():
    x = pink_noise(seconds=1, channels=2)
    np.testing.assert_array_equal(virtual_bass(x, VirtualBassSpec())[0].samples, virtual_bass(x, VirtualBassSpec())[0].samples)


@pytest.mark.parametrize("field, value", [
    ("cutoff_hz", True), ("cutoff_hz", "80"), ("cutoff_hz", 29.9), ("cutoff_hz", 251),
    ("harmonics_gain_db", 24.1), ("drive", 0.5), ("upper_hz", 159.0), ("upper_hz", 2001),
    ("bass_min_hz", 4.9), ("bass_min_hz", 65.0), ("alignment_f0_hz", 15.0), ("alignment_f0_hz", 90.0),
    ("nld", "tanh"), ("alignment", "auto"), ("latency_mode", "causal"), ("latency_mode", "compensated"),
    ("oversample", 3), ("oversample", 2.0), ("activity_floor_dbfs", -30), ("harmonic_balance", 1.1),
    ("highpass_dry", 1), ("envelope_enabled", "yes"), ("stereo_link", None), ("enabled", 0),
])
def test_spec_rejects_bad_values(field, value):
    with pytest.raises(ValueError, match=field.split("_hz")[0] if field != "upper_hz" else "upper_hz"):
        VirtualBassSpec(**{field: value})


@pytest.mark.parametrize("data, message", [
    ([1], "JSON object"), ({"oversampling": 4}, "unknown virtual bass keys"), ({"nld": "tanh"}, "Unknown nld"),
])
def test_from_dict_explains_what_is_wrong(data, message):
    with pytest.raises(ValueError, match=message):
        VirtualBassSpec.from_dict(data)


def test_spec_is_frozen_and_checks_the_rate():
    spec = VirtualBassSpec(cutoff_hz=200, upper_hz=2000)
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.cutoff_hz = 90
    with pytest.raises(ValueError, match="Nyquist"):
        virtual_bass(AudioBuffer(np.zeros(100), 4000), spec)


def test_rejects_wrong_argument_types():
    with pytest.raises(ValueError, match="AudioBuffer"):
        virtual_bass(np.zeros(10), VirtualBassSpec())
    with pytest.raises(ValueError, match="VirtualBassSpec"):
        virtual_bass(sine(50, seconds=0.1), {"cutoff_hz": 80})
    with pytest.raises(ValueError, match="FilterChain"):
        virtual_bass(sine(50, seconds=0.1), VirtualBassSpec(), boost=[FilterSpec("low_shelf", 100, gain_db=3)])


# --- remaining branches ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 3, 7])
def test_very_short_buffers_get_a_constant_rms_envelope(n):
    # Inside virtual_bass() the padding makes buffers long; generate_harmonics() alone
    # reaches the short-buffer branch (<= 15 samples at the NLD's rate, 2x oversampled).
    from backend.dsp.virtual_bass import _envelope
    x = np.random.default_rng(n).standard_normal((n, 2)) * 0.3
    env = _envelope(x, 80.0, FS)
    np.testing.assert_allclose(env, np.sqrt(2 * np.mean(x ** 2, axis=0, keepdims=True)) * np.ones((n, 1)))
    bass, harm = generate_harmonics(AudioBuffer(x, FS), VirtualBassSpec())
    assert harm.frames == n and np.all(np.isfinite(harm.samples))


def test_reference_harmonic_near_nyquist_is_skipped_in_alignment():
    # At a very low sample rate 3 f0 can exceed 0.45 fs; that harmonic adds no delay term.
    spec = VirtualBassSpec(cutoff_hz=250, upper_hz=500, alignment_f0_hz=200, nld="arctan")
    assert path_offset_samples(spec, 1200) == 0


def test_linear_residual_of_silent_output_is_undefined():
    from backend.dsp.virtual_bass import _linear_residual_db
    assert _linear_residual_db(np.zeros((10, 2)), np.ones((10, 2))) is None
    assert _linear_residual_db(np.ones((10, 1)), np.zeros((10, 1))) == pytest.approx(-300.0)


# --- dry_bass_db: how much original bass the dry path keeps ----------------------------------------

def test_dry_bass_default_is_the_plain_cut():
    from backend.dsp.virtual_bass import dry_path
    x = pink_noise(seconds=1)
    np.testing.assert_array_equal(dry_path(x, VirtualBassSpec()).samples,
                                  FilterChain([FilterSpec("highpass", 80, **LR4_HP)]).apply(x).samples)
    assert dry_path(x, VirtualBassSpec(highpass_dry=False)) is x


@pytest.mark.parametrize("db", [-60.0, -12.0, -6.0, 0.0])
def test_dry_bass_response_is_high_plus_scaled_low(db):
    # Exact transfer function from the impulse response (a noise ratio would be ~0.3 dB off).
    from backend.dsp.virtual_bass import dry_path
    n = 1 << 17
    impulse = np.zeros(n)
    impulse[0] = 1.0
    y = dry_path(AudioBuffer(impulse, FS), VirtualBassSpec(dry_bass_db=db)).samples[:, 0]
    freqs = np.fft.rfftfreq(n, 1 / FS)
    pick = [np.argmin(np.abs(freqs - fr)) for fr in (30.0, 60.0, 80.0, 120.0, 300.0)]
    hp = FilterChain([FilterSpec("highpass", 80, **LR4_HP)]).response(freqs[pick], FS)
    lp = FilterChain([FilterSpec("lowpass", 80, **LR4_HP)]).response(freqs[pick], FS)
    expected = hp + 10 ** (db / 20) * lp
    np.testing.assert_allclose(np.fft.rfft(y)[pick], expected, atol=1e-6)
    if db == 0.0:
        np.testing.assert_allclose(np.abs(expected), 1.0, atol=1e-9)   # LR4 high + low is all-pass


def test_keeping_dry_bass_restores_the_punch_region():
    # The reason for the option: with the cut, 80-120 Hz passes through two high-passes.
    from backend.dsp.virtual_bass import dry_path
    x = pink_noise(seconds=2)
    speaker = FilterChain([FilterSpec("highpass", 80, order=4)])
    def at_100(buf):
        Y, X = np.fft.rfft(speaker.apply(buf).samples[:, 0]), np.fft.rfft(x.samples[:, 0])
        f = np.fft.rfftfreq(x.frames, 1 / FS)
        return 20 * np.log10(np.mean(np.abs(Y / X)[(f > 97) & (f < 103)]))
    cut, half, kept = (at_100(dry_path(x, VirtualBassSpec(**k))) for k in ({}, {"dry_bass_db": -6.0}, {"highpass_dry": False}))
    assert cut < half < kept and kept - cut > 2.5   # measured -3.6, -2.0, -0.7 dB


@pytest.mark.parametrize("kwargs", [dict(dry_bass_db=0.5), dict(dry_bass_db=-61.0), dict(dry_bass_db=True),
                                    dict(dry_bass_db="-6"), dict(dry_bass_db=-6.0, highpass_dry=False)])
def test_dry_bass_validation(kwargs):
    with pytest.raises(ValueError, match="dry_bass_db"):
        VirtualBassSpec(**kwargs)


def test_dry_bass_reaches_the_output_and_presets():
    x = pink_noise(seconds=1)
    spec = VirtualBassSpec(dry_bass_db=-6.0)
    out, report = virtual_bass(x, spec)
    from backend.dsp.virtual_bass import dry_path
    padded = AudioBuffer(np.concatenate([x.samples, np.zeros((report.path_offset_samples, 1))]), FS)
    harm = generate_harmonics(padded, spec)[1].samples[report.path_offset_samples: report.path_offset_samples + x.frames]
    np.testing.assert_allclose(out.samples, dry_path(x, spec).samples + harm, atol=1e-12)
    assert VirtualBassSpec.from_dict(json.loads(json.dumps(spec.to_dict()))).dry_bass_db == -6.0