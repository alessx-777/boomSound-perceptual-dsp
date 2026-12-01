import itertools
import json
from dataclasses import replace

import numpy as np
import pytest

from backend.dsp.audio_engine import AudioBuffer
from backend.dsp.filters import (
    MAX_GAIN_DB, MAX_Q, MIN_FREQ_HZ, MIN_Q, FilterChain, FilterSpec, crossover,
    log_frequencies, sos_problem,
)

FS = 48000


def mag_db(chain, freq, fs=FS):
    return float(20 * np.log10(np.abs(chain.response(np.array([freq]), fs)[0])))


def chain(*specs):
    return FilterChain(list(specs))


def test_validation():
    with pytest.raises(ValueError):
        FilterSpec("peaking", -10)
    with pytest.raises(ValueError):
        FilterSpec("lowpass", 100, order=3, alignment="linkwitz_riley")
    with pytest.raises(ValueError):
        FilterSpec("bandstop", 100)
    with pytest.raises(ValueError):
        FilterSpec("peaking", 30000).design(FS)


@pytest.mark.parametrize("gain", [-12.0, -3.0, 6.0, 12.0])
def test_peaking_gain_at_centre(gain):
    c = chain(FilterSpec("peaking", 80, q=2, gain_db=gain))
    assert mag_db(c, 80) == pytest.approx(gain, abs=1e-6)
    assert mag_db(c, 10000) == pytest.approx(0.0, abs=0.05)


def test_low_shelf_and_high_shelf():
    low = chain(FilterSpec("low_shelf", 100, gain_db=6))
    assert mag_db(low, 15) == pytest.approx(6.0, abs=0.1)
    assert mag_db(low, 100) == pytest.approx(3.0, abs=0.05)  # half gain at corner
    assert mag_db(low, 5000) == pytest.approx(0.0, abs=0.05)
    high = chain(FilterSpec("high_shelf", 3000, gain_db=-4))
    assert mag_db(high, 18000) == pytest.approx(-4.0, abs=0.15)
    assert mag_db(high, 50) == pytest.approx(0.0, abs=0.01)


@pytest.mark.parametrize("order", [1, 2, 4, 8])
def test_butterworth_minus_3db_and_slope(order):
    hp = chain(FilterSpec("highpass", 100, order=order))
    assert mag_db(hp, 100) == pytest.approx(-3.01, abs=0.02)
    slope = mag_db(hp, 25) - mag_db(hp, 12.5)  # one octave, deep in the stopband
    assert slope == pytest.approx(6.02 * order, abs=0.5)


@pytest.mark.parametrize("order", [2, 4, 8])
def test_linkwitz_riley_minus_6db(order):
    lp = chain(FilterSpec("lowpass", 2000, order=order, alignment="linkwitz_riley"))
    assert mag_db(lp, 2000) == pytest.approx(-6.02, abs=0.02)


def test_resonant_highpass_q():
    hp = chain(FilterSpec("highpass", 35, q=1.4, order=2, alignment="q"))
    freqs = np.geomspace(20, 200, 400)
    peak = np.max(20 * np.log10(np.abs(hp.response(freqs, FS))))
    assert peak > 3.0  # Q=1.4 gives a ~3.4 dB bump above the corner


@pytest.mark.parametrize("order", [2, 4, 6, 8])
def test_lr_crossover_sums_flat(order):
    xo = crossover(1500, order=order)
    freqs = np.geomspace(20, 20000, 300)
    total = 20 * np.log10(np.abs(xo.summed_response(freqs, FS)))
    np.testing.assert_allclose(total, 0.0, atol=0.01)


def test_chain_response_is_product():
    a = FilterSpec("peaking", 60, q=1, gain_db=6)
    b = FilterSpec("highpass", 30, order=4)
    freqs = np.geomspace(10, 1000, 50)
    np.testing.assert_allclose(
        chain(a, b).response(freqs, FS), chain(a).response(freqs, FS) * chain(b).response(freqs, FS),
        rtol=1e-9)


def test_disabled_filter_is_bypassed():
    off = chain(FilterSpec("peaking", 100, gain_db=12, enabled=False))
    assert mag_db(off, 100) == pytest.approx(0.0, abs=1e-9)


def test_applied_sine_matches_predicted_gain():
    c = chain(FilterSpec("low_shelf", 120, gain_db=8), FilterSpec("highpass", 30, order=4))
    t = np.arange(FS * 2) / FS
    out = c.apply(AudioBuffer(0.1 * np.sin(2 * np.pi * 50 * t), FS))
    steady = out.samples[FS:, 0]  # skip the transient
    measured = 20 * np.log10(np.max(np.abs(steady)) / 0.1)
    assert measured == pytest.approx(mag_db(c, 50), abs=0.05)


def test_stability_and_headroom():
    c = chain(FilterSpec("peaking", 45, q=4, gain_db=9), FilterSpec("highpass", 25, order=8))
    for fs in (44100, 48000, 96000):
        assert c.is_stable(fs)
    assert c.max_gain_db(FS) == pytest.approx(9.0, abs=0.5)


def test_json_roundtrip_and_portability():
    c = FilterChain([FilterSpec("peaking", 55, q=1.2, gain_db=4),
                     FilterSpec("highpass", 28, order=4, alignment="linkwitz_riley")], name="sub")
    back = FilterChain.from_json(c.to_json())
    assert back == c
    np.testing.assert_allclose(back.sos(96000), c.sos(96000))


def test_biquad_export_conventions():
    c = chain(FilterSpec("peaking", 100, q=1, gain_db=3))
    std = c.export_biquads(FS)[0]
    mini = c.export_biquads(FS, convention="minidsp")[0]
    assert mini["b0"] == std["b0"] and mini["a1"] == -std["a1"] and mini["a2"] == -std["a2"]


def test_response_table_for_frontend():
    import json
    table = chain(FilterSpec("highpass", 40, order=4)).response_table(FS, n_points=128)
    json.dumps(table)
    assert len(table["freq_hz"]) == 128
    assert table["group_delay_ms"][0] > table["group_delay_ms"][-1]  # HPF delays bass


# --- hardening: types, bounds, untrusted presets -------------------------------



@pytest.mark.parametrize("field, value", [
    ("order", True), ("order", np.bool_(True)), ("order", 2.0), ("order", 2.5), ("order", "4"),
    ("freq", True), ("freq", "100"), ("freq", None), ("freq", np.nan), ("freq", np.inf), ("freq", 0),
    ("q", True), ("q", None), ("q", 0), ("q", MIN_Q / 2), ("q", MAX_Q * 2),
    ("gain_db", None), ("gain_db", True), ("gain_db", np.nan), ("gain_db", MAX_GAIN_DB + 0.1),
    ("gain_db", -1000), ("enabled", "no"), ("enabled", 1), ("enabled", None),
    ("alignment", "xyz"), ("alignment", None), ("kind", None), ("kind", ["peaking"]),
])
def test_spec_rejects_bad_values(field, value):
    args = {"kind": "highpass", "freq": 100.0}
    args[field] = value
    with pytest.raises(ValueError, match=field if field not in ("kind", "alignment") else "Unknown"):
        FilterSpec(**args)


def test_spec_accepts_numpy_types_and_normalises_them():
    spec = FilterSpec("highpass", np.float32(80), q=np.float64(0.7), order=np.int64(4), enabled=np.bool_(True))
    assert type(spec.freq) is float and type(spec.q) is float
    assert type(spec.order) is int and type(spec.enabled) is bool
    FilterChain([spec]).to_json()  # used to crash on np.int64


def test_bounds_are_inclusive():
    FilterSpec("peaking", 100, q=MIN_Q, gain_db=-MAX_GAIN_DB)
    FilterSpec("peaking", 100, q=MAX_Q, gain_db=MAX_GAIN_DB)


@pytest.mark.parametrize("rate", [True, 0, -48000, 48000.0])
def test_design_rejects_bad_rates(rate):
    with pytest.raises(ValueError, match="sample_rate"):
        FilterSpec("peaking", 100).design(rate)


def test_disabled_filter_is_bypass_at_any_rate():
    off = FilterSpec("peaking", 30000, gain_db=6, enabled=False)
    np.testing.assert_array_equal(off.design(FS), [[1, 0, 0, 1, 0, 0]])
    on = FilterSpec("peaking", 30000, gain_db=6)
    with pytest.raises(ValueError, match="Nyquist"):
        on.design(FS)


def test_stable_and_finite_at_every_bound_and_rate():
    noise = np.random.default_rng(0).standard_normal(2048) * 0.1
    for fs in (8000, 44100, 48000, 192000):
        freqs = (MIN_FREQ_HZ, 20, 1000, fs / 2 * 0.999)
        specs = [FilterSpec(k, f, q=q, gain_db=g) for k, f, q, g in itertools.product(
            ("peaking", "low_shelf", "high_shelf"), freqs, (MIN_Q, MAX_Q), (-MAX_GAIN_DB, MAX_GAIN_DB))]
        for kind, f in itertools.product(("highpass", "lowpass"), freqs):
            specs += [FilterSpec(kind, f, order=o) for o in range(1, 9)]
            specs += [FilterSpec(kind, f, order=o, alignment="linkwitz_riley") for o in (2, 4, 6, 8)]
        for spec in specs:
            c = FilterChain([spec])
            assert c.is_stable(fs), (fs, spec)
            c.apply(AudioBuffer(noise, fs))  # AudioBuffer would reject NaN/inf output


# --- chain ---------------------------------------------------------------------

@pytest.mark.parametrize("filters", [None, "peaking", 5, {"kind": "peaking"}, FilterSpec("peaking", 100)])
def test_chain_rejects_non_lists(filters):
    with pytest.raises(ValueError, match="filters"):
        FilterChain(filters)


def test_chain_rejects_dict_entries_with_a_hint():
    with pytest.raises(ValueError, match="from_dict"):
        FilterChain([{"kind": "peaking", "freq": 100}])


def test_chain_accepts_tuple_and_add_still_works():
    c = FilterChain((FilterSpec("peaking", 100),)).add(FilterSpec("peaking", 200))
    assert isinstance(c.filters, list) and len(c.filters) == 2


def test_add_and_direct_edits_are_checked():
    c = FilterChain()
    with pytest.raises(ValueError):
        c.add({"kind": "peaking", "freq": 100})
    c.filters.append("garbage")  # the list is public: sos() re-checks it
    with pytest.raises(ValueError, match="filter #0"):
        c.sos(FS)


def test_chain_name_must_be_string():
    with pytest.raises(ValueError, match="name"):
        FilterChain(name=123)


def test_default_filters_are_not_shared():
    FilterChain().add(FilterSpec("peaking", 100))
    assert FilterChain().filters == []


@pytest.mark.parametrize("freqs", [[-5.0], [FS], [np.nan], [[100.0, 200.0]]])
def test_response_rejects_bad_frequencies(freqs):
    with pytest.raises(ValueError, match="freqs"):
        chain().response(np.array(freqs), FS)


def test_response_edge_frequencies_and_empty():
    c = chain(FilterSpec("peaking", 100, gain_db=6))
    assert c.response(np.array([0.0, FS / 2]), FS).shape == (2,)
    assert c.response(np.array([]), FS).shape == (0,)
    assert c.response(100.0, FS).shape == (1,)


@pytest.mark.parametrize("n_points, f_min", [(0, 10), (1, 10), (True, 10), (2.0, 10),
                                             (64, 0), (64, -1), (64, 30000), (64, np.nan)])
def test_log_frequencies_rejects_bad_grids(n_points, f_min):
    with pytest.raises(ValueError):
        log_frequencies(FS, n_points, f_min)


def test_log_frequencies_minimal_grid_is_ascending():
    grid = log_frequencies(FS, 2, 10)
    assert grid[0] == pytest.approx(10) and grid[1] > grid[0]


def test_apply_empty_audio():
    c = chain(FilterSpec("peaking", 100, gain_db=6))
    for channels in (1, 2):
        out = c.apply(AudioBuffer(np.zeros((0, channels)), FS))
        assert (out.frames, out.channels) == (0, channels)


def test_apply_empty_audio_still_checks_the_chain():
    with pytest.raises(ValueError, match="Nyquist"):
        chain(FilterSpec("peaking", 10000)).apply(AudioBuffer(np.zeros(0), 16000))


def test_crossover_apply_empty_and_bad_order():
    low, high = crossover(1000).apply(AudioBuffer(np.zeros((0, 2)), FS))
    assert low.frames == high.frames == 0
    with pytest.raises(ValueError):
        crossover(1000, order=True)


def test_export_rejects_unknown_convention():
    with pytest.raises(ValueError, match="convention"):
        chain().export_biquads(FS, convention="bad")


# --- presets from untrusted JSON ---------------------------------------------

@pytest.mark.parametrize("text, message", [
    ("not json", "valid JSON"),
    ("[1, 2]", "JSON object"),
    ('{"filters": 5}', "must be a list"),
    ('{"filters": null}', "must be a list"),
    ('{"filters": [5]}', "#0 must be an object"),
    ('{"filters": [{"freq": 100}]}', r"#0: missing \['kind'\]"),
    ('{"filters": [{"kind": "peaking"}]}', r"#0: missing \['freq'\]"),
    ('{"filters": [{"kind": "peaking", "freq": 100, "foo": 1}]}', r"#0: unknown keys \['foo'\]"),
    ('{"filters": [{"kind": "peaking", "freq": NaN}]}', "#0: freq must be finite"),
    ('{"filters": [{"kind": "peaking", "freq": 100}, {"kind": "highpass", "freq": 50, "order": 4.5}]}',
     "#1: order must be an integer"),
    ('{"filters": [{"kind": "peaking", "freq": 100, "enabled": "true"}]}', "#0: enabled"),
    ('{"name": 123}', "name must be a string"),
    ('{"name": "x", "version": 2}', r"unknown preset keys: \['version'\]"),
])
def test_from_json_explains_what_is_wrong(text, message):
    with pytest.raises(ValueError, match=message):
        FilterChain.from_json(text)


def test_from_json_minimal_and_empty():
    assert FilterChain.from_json("{}").filters == []
    c = FilterChain.from_json('{"filters": [{"kind": "low_shelf", "freq": 80, "gain_db": 6}]}')
    assert mag_db(c, 15) == pytest.approx(6.0, abs=0.1)


def test_to_json_is_strict_json():
    text = chain(FilterSpec("peaking", 100, gain_db=3)).to_json()
    assert "NaN" not in text and "Infinity" not in text
    assert FilterChain.from_json(text).to_dict() == json.loads(text)



# --- frequency floor and stability guarantee -----------------------------------

@pytest.mark.parametrize("freq", [0.999, 0.5, 1e-4, 1e-9])
def test_rejects_frequencies_below_1_hz(freq):
    with pytest.raises(ValueError, match="freq"):
        FilterSpec("highpass", freq, order=8)


def test_1_hz_is_the_worst_accepted_case_and_is_stable():
    # 8th-order Butterworth/LR at the floor and at the highest common rate:
    # poles closest to the unit circle among all accepted filters.
    for alignment, order in (("butterworth", 8), ("linkwitz_riley", 8)):
        for kind in ("highpass", "lowpass"):
            c = chain(FilterSpec(kind, MIN_FREQ_HZ, order=order, alignment=alignment))
            assert sos_problem(c.sos(192000)) is None


@pytest.mark.parametrize("sos, reason", [
    ([[1, 0, 0, 1, 0, 1.0]], "unstable"),         # |a2| = 1: poles on the circle
    ([[1, 0, 0, 1, 0, 1.5]], "unstable"),         # |a2| > 1
    ([[1, 0, 0, 1, -2.0, 0.99]], "unstable"),     # |a1| >= 1 + a2: real pole outside
    ([[1, 0, 0, 1, 2.0, 0.999]], "unstable"),
    ([[1, 0, 0, 1, 0, np.nan]], "non-finite"),
    ([[1, 0, 0, 1, 0, np.inf]], "non-finite"),
    ([[1, 0, 0, 2, 0, 0]], "a0"),
    ([[1, 0, 0, 1, 0]], "shape"),
    (np.zeros((0, 6)), "shape"),
])
def test_sos_problem_detects_bad_sections(sos, reason):
    assert reason in sos_problem(np.array(sos, dtype=float))


def test_stability_triangle_agrees_with_roots_away_from_the_circle():
    rng = np.random.default_rng(1)
    for a1, a2 in rng.uniform(-2.5, 2.5, size=(5000, 2)):
        radius = np.max(np.abs(np.roots([1.0, a1, a2])))
        if abs(radius - 1.0) < 1e-6:
            continue  # np.roots itself is unreliable here: that is the point
        assert (sos_problem(np.array([[1, 0, 0, 1, a1, a2]])) is None) == (radius < 1.0)


def test_design_refuses_unstable_coefficients(monkeypatch):
    spec = FilterSpec("peaking", 100, gain_db=3)
    monkeypatch.setattr(FilterSpec, "_coefficients", lambda self, fs: np.array([[1, 0, 0, 1, 0, 1.2]]))
    with pytest.raises(ValueError, match="unstable"):
        spec.design(FS)


def test_apply_refuses_before_processing_any_sample(monkeypatch):
    import backend.dsp.filters as filters_module

    def must_not_run(*args, **kwargs):
        raise AssertionError("sosfilt ran with an unstable filter")

    monkeypatch.setattr(FilterSpec, "_coefficients", lambda self, fs: np.array([[1, 0, 0, 1, 0, np.nan]]))
    monkeypatch.setattr(filters_module, "sosfilt", must_not_run)
    with pytest.raises(ValueError, match="non-finite"):
        chain(FilterSpec("peaking", 100)).apply(AudioBuffer(np.ones(100) * 0.1, FS))


# --- reference checks: real signals against theory ------------------------------

REFERENCE_SPECS = [
    FilterSpec("peaking", 60, q=4, gain_db=9),
    FilterSpec("peaking", 2500, q=0.7, gain_db=-6),
    FilterSpec("low_shelf", 80, gain_db=6),
    FilterSpec("high_shelf", 4000, gain_db=-4),
    FilterSpec("highpass", 25, order=8),
    FilterSpec("lowpass", 120, order=4, alignment="linkwitz_riley"),
    FilterSpec("highpass", 35, q=1.4, alignment="q"),
]


def impulse(n, fs=FS, channels=1):
    x = np.zeros((n, channels))
    x[0] = 1.0
    return AudioBuffer(x, fs)


# TEST 1: stereo channels are processed independently
def test_left_channel_never_leaks_into_right():
    rng = np.random.default_rng(2)
    left = rng.standard_normal(FS) * 0.1
    c = FilterChain(list(REFERENCE_SPECS))
    out = c.apply(AudioBuffer(np.column_stack([left, np.zeros(FS)]), FS))
    assert np.all(out.samples[:, 1] == 0.0)  # bit-exact silence on the right
    mono = c.apply(AudioBuffer(left, FS))
    np.testing.assert_array_equal(out.samples[:, 0], mono.samples[:, 0])


def test_stereo_equals_two_mono_passes():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((FS, 2)) * 0.1
    c = FilterChain(list(REFERENCE_SPECS))
    out = c.apply(AudioBuffer(x, FS))
    for ch in (0, 1):
        np.testing.assert_array_equal(out.samples[:, ch], c.apply(AudioBuffer(x[:, ch], FS)).samples[:, 0])


# TEST 2: impulse response -> FFT matches the theoretical response
@pytest.mark.parametrize("spec", REFERENCE_SPECS, ids=lambda s: f"{s.kind}-{s.freq:g}")
def test_impulse_fft_matches_theory(spec):
    n = 2 ** 18  # 5.5 s: long enough for every reference filter to decay
    c = chain(spec)
    h_time = c.apply(impulse(n)).samples[:, 0]
    tail = h_time[-n // 10:]
    assert np.sum(tail ** 2) < 1e-20 * max(np.sum(h_time ** 2), 1.0)  # truncation is negligible

    measured = np.fft.rfft(h_time)
    freqs = np.fft.rfftfreq(n, 1 / FS)[1:-1]  # skip DC and Nyquist (zeros of HP/LP)
    theory = c.response(freqs, FS)
    measured = measured[1:-1]
    audible = np.abs(theory) > 10 ** (-60 / 20)  # compare where the filter passes signal
    mag_err = 20 * np.log10(np.abs(measured[audible]) / np.abs(theory[audible]))
    assert np.max(np.abs(mag_err)) < 0.01
    phase_err = np.angle(measured[audible] / theory[audible])
    assert np.max(np.abs(phase_err)) < 1e-3


def test_impulse_fft_of_full_chain_matches_product_of_responses():
    n = 2 ** 18
    c = FilterChain(list(REFERENCE_SPECS))
    measured = np.fft.rfft(c.apply(impulse(n)).samples[:, 0])[1:-1]
    freqs = np.fft.rfftfreq(n, 1 / FS)[1:-1]
    theory = c.response(freqs, FS)
    audible = np.abs(theory) > 10 ** (-60 / 20)
    np.testing.assert_allclose(np.abs(measured[audible]), np.abs(theory[audible]), rtol=1e-3)


# TEST 3: a preset gives the same response at every sample rate
PORTABLE_PRESET = FilterChain([
    FilterSpec("highpass", 28, order=4, alignment="linkwitz_riley"),
    FilterSpec("low_shelf", 90, q=0.6, gain_db=5),
    FilterSpec("peaking", 160, q=2.5, gain_db=-4),
    FilterSpec("lowpass", 2000, order=2),
], name="home-sub")


@pytest.mark.parametrize("fs", [44100, 88200, 96000, 192000])
def test_preset_response_is_portable_across_rates(fs):
    freqs = np.geomspace(10, 1000, 200)  # the band this preset is about
    ref = 20 * np.log10(np.abs(PORTABLE_PRESET.response(freqs, 48000)))
    other = 20 * np.log10(np.abs(PORTABLE_PRESET.response(freqs, fs)))
    np.testing.assert_allclose(other, ref, atol=0.05)


@pytest.mark.parametrize("fs", [44100, 48000, 96000, 192000])
def test_design_targets_are_exact_at_every_rate(fs):
    # Bilinear pre-warping pins these points exactly, at any rate.
    assert mag_db(chain(FilterSpec("peaking", 160, q=2.5, gain_db=-4)), 160, fs) == pytest.approx(-4.0, abs=1e-6)
    assert mag_db(chain(FilterSpec("highpass", 28, order=4)), 28, fs) == pytest.approx(-3.0103, abs=1e-3)
    assert mag_db(chain(FilterSpec("lowpass", 2000, order=4, alignment="linkwitz_riley")), 2000, fs) == \
        pytest.approx(-6.0206, abs=1e-3)


def test_portability_breaks_only_near_nyquist_as_expected():
    # Bilinear "cramping": a peak at 15 kHz is squeezed at 44.1 kHz. This is
    # a property of the method, documented here so nobody mistakes it for a bug.
    c = chain(FilterSpec("peaking", 15000, q=1, gain_db=6))
    above = np.array([19000.0])
    assert abs(mag_db(c, above[0], 44100) - mag_db(c, above[0], 192000)) > 0.5


# TEST 4: Crossover.apply() on a real signal, including polarity
@pytest.mark.parametrize("order", [2, 4, 6, 8])
def test_crossover_apply_sums_flat_on_a_real_signal(order):
    n = 2 ** 16
    xo = crossover(1500, order=order)
    low, high = xo.apply(impulse(n))
    total = np.fft.rfft(low.samples[:, 0] + high.samples[:, 0])
    freqs = np.fft.rfftfreq(n, 1 / FS)
    band = (freqs > 20) & (freqs < 20000)
    np.testing.assert_allclose(20 * np.log10(np.abs(total[band])), 0.0, atol=0.01)


@pytest.mark.parametrize("order, inverted", [(2, True), (4, False), (6, True), (8, False)])
def test_crossover_apply_really_inverts_the_high_way(order, inverted):
    rng = np.random.default_rng(4)
    x = AudioBuffer(rng.standard_normal((FS // 2, 2)) * 0.1, FS)
    xo = crossover(1500, order=order)
    low, high = xo.apply(x)
    raw_high = xo.high.apply(x).samples
    np.testing.assert_array_equal(high.samples, -raw_high if inverted else raw_high)
    np.testing.assert_array_equal(low.samples, xo.low.apply(x).samples)


def test_crossover_without_inversion_would_notch():
    # Proof that the polarity flip matters: LR2 summed in phase cancels at fc.
    n = 2 ** 16
    xo = crossover(1500, order=2)
    low = xo.low.apply(impulse(n)).samples[:, 0]
    high = xo.high.apply(impulse(n)).samples[:, 0]
    freqs = np.fft.rfftfreq(n, 1 / FS)
    k = np.argmin(np.abs(freqs - 1500))
    assert 20 * np.log10(np.abs(np.fft.rfft(low + high)[k])) < -40


# TEST 5: bypass leaves audio bit-identical
def test_bypass_returns_identical_audio():
    rng = np.random.default_rng(5)
    x = AudioBuffer(rng.standard_normal((4096, 2)) * 0.5, FS)
    all_off = FilterChain([replace(s, enabled=False) for s in REFERENCE_SPECS])
    for c in (FilterChain(), all_off):
        out = c.apply(x)
        assert out is x
        np.testing.assert_array_equal(out.samples, x.samples)


def test_disabled_filter_has_no_effect_inside_an_active_chain():
    rng = np.random.default_rng(6)
    x = AudioBuffer(rng.standard_normal(8192) * 0.1, FS)
    hp = FilterSpec("highpass", 30, order=4)
    with_off = FilterChain([hp, FilterSpec("peaking", 100, gain_db=12, enabled=False)])
    np.testing.assert_array_equal(with_off.apply(x).samples, chain(hp).apply(x).samples)



# TEST 6: group delay against analytic references, in milliseconds
@pytest.mark.parametrize("fs", [44100, 48000, 96000])
def test_group_delay_of_one_sample_delay(monkeypatch, fs):
    # H(z) = z^-1 has a group delay of exactly one sample = 1000 / fs ms.
    monkeypatch.setattr(FilterChain, "sos", lambda self, rate: np.array([[0.0, 1.0, 0.0, 1.0, 0.0, 0.0]]))
    gd = FilterChain().group_delay_ms(log_frequencies(fs, 64), fs)
    np.testing.assert_allclose(gd, 1000.0 / fs, rtol=1e-9)


def test_group_delay_of_two_cascaded_delays_adds_up(monkeypatch):
    delay = [0.0, 1.0, 0.0, 1.0, 0.0, 0.0]
    monkeypatch.setattr(FilterChain, "sos", lambda self, rate: np.array([delay, delay]))
    np.testing.assert_allclose(FilterChain().group_delay_ms(np.array([100.0, 5000.0]), FS), 2000.0 / FS)


def test_group_delay_matches_independent_phase_derivative():
    # Independent reference: -d(phase)/d(omega) on a very fine linear grid.
    c = chain(FilterSpec("lowpass", 500, order=1))
    freqs = np.linspace(20, 20000, 200001)
    phase = np.unwrap(np.angle(c.response(freqs, FS)))
    numeric_ms = -np.gradient(phase, 2 * np.pi * freqs) * 1e3
    probe = np.array([50.0, 500.0, 5000.0])
    idx = [np.argmin(np.abs(freqs - f)) for f in probe]
    np.testing.assert_allclose(c.group_delay_ms(probe, FS), numeric_ms[idx], rtol=1e-4)


def test_group_delay_dc_value_of_first_order_lowpass():
    # At DC an RC low-pass delays by tau = 1 / (2*pi*fc); the bilinear version
    # matches it to well under 1 % for fc << fs.
    fc = 100.0
    gd = chain(FilterSpec("lowpass", fc, order=1)).group_delay_ms(np.array([1.0]), FS)[0]
    assert gd == pytest.approx(1000.0 / (2 * np.pi * fc), rel=0.01)


def test_response_table_uses_exact_group_delay():
    c = chain(FilterSpec("highpass", 40, order=4))
    table = c.response_table(FS, n_points=64)
    np.testing.assert_allclose(table["group_delay_ms"], c.group_delay_ms(np.array(table["freq_hz"]), FS),
                               atol=1e-3)


# --- coverage gaps ---------------------------------------------------------------

@pytest.mark.parametrize("kind", ["highpass", "lowpass"])
@pytest.mark.parametrize("q", [0.5, 1 / np.sqrt(2), 1.4, 4.0])
def test_resonant_q_filter_has_gain_q_at_corner(kind, q):
    # Analytic property of a 2nd-order high/low-pass: |H(f0)| = Q exactly
    # (bilinear pre-warping pins f0), e.g. Q = 1.4 -> +2.92 dB at the corner.
    c = chain(FilterSpec(kind, 50 if kind == "highpass" else 2000, q=q, alignment="q"))
    f0 = c.filters[0].freq
    assert mag_db(c, f0) == pytest.approx(20 * np.log10(q), abs=1e-6)


def test_resonant_lowpass_q_butterworth_equals_butterworth():
    freqs = np.geomspace(20, 20000, 100)
    q_version = chain(FilterSpec("lowpass", 2000, q=1 / np.sqrt(2), alignment="q"))
    butter_version = chain(FilterSpec("lowpass", 2000, order=2))
    np.testing.assert_allclose(np.abs(q_version.response(freqs, FS)),
                               np.abs(butter_version.response(freqs, FS)), atol=1e-9)


def test_resonant_lowpass_slopes_and_passes_dc():
    c = chain(FilterSpec("lowpass", 1000, q=1.0, alignment="q"))
    assert mag_db(c, 10) == pytest.approx(0.0, abs=1e-3)
    assert mag_db(c, 8000) - mag_db(c, 16000) > 11.0  # ~12 dB/oct, steeper near Nyquist


@pytest.mark.parametrize("order", [0, 9, -1])
def test_butterworth_order_out_of_range(order):
    with pytest.raises(ValueError, match="Butterworth order must be between 1 and 8"):
        FilterSpec("highpass", 100, order=order)


@pytest.mark.parametrize("order", [1, 4])
def test_q_alignment_requires_order_2(order):
    with pytest.raises(ValueError, match='alignment="q" is a 2nd-order filter'):
        FilterSpec("lowpass", 100, q=1.2, order=order, alignment="q")


def test_log_frequencies_f_min_equal_to_upper_limit():
    upper = 0.999 * FS / 2
    with pytest.raises(ValueError, match="must be below"):
        log_frequencies(FS, 16, upper)
    assert log_frequencies(FS, 16, upper * 0.999)[-1] == pytest.approx(upper)


def test_with_filter_returns_modified_copy():
    original = FilterChain([FilterSpec("highpass", 30, order=4), FilterSpec("peaking", 60, gain_db=3)],
                           name="sub")
    candidate = original.with_filter(1, gain_db=6, q=2.0)
    assert candidate.filters[1].gain_db == 6.0 and candidate.filters[1].q == 2.0
    assert candidate.filters[0] is original.filters[0] and candidate.name == "sub"
    assert original.filters[1].gain_db == 3.0  # original untouched
    assert candidate.filters is not original.filters


def test_with_filter_validates_and_checks_index():
    c = FilterChain([FilterSpec("peaking", 60, gain_db=3)])
    with pytest.raises(ValueError, match="gain_db"):
        c.with_filter(0, gain_db=100)
    with pytest.raises(IndexError):
        c.with_filter(5, gain_db=1)
    assert c.with_filter(-1, freq=80).filters[0].freq == 80.0  # Python-style negative index