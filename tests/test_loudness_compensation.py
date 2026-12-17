import json

import numpy as np
import pytest

from backend.dsp.audio_engine import AudioBuffer
from backend.dsp.hybrid_bass import HybridBassSpec
from backend.dsp.loudness_compensation import (
    ISO_FREQS, CompensationPlan, LoudnessSpec, apply, compensation_db, iso226_spl, plan, with_harmonics,
)
from backend.dsp.spectral_bass import SpectralBassSpec
from backend.dsp.virtual_bass import MAX_HARMONICS_GAIN_DB, VirtualBassSpec
from signal_helpers import FS, pink_noise

GRID = np.geomspace(20, 2000, 200)


def eq_db(p, freqs=GRID):
    return 20 * np.log10(np.abs(p.eq.response(freqs, p.sample_rate)))


# --- ISO 226 --------------------------------------------------------------------------------------

@pytest.mark.parametrize("phon", [20, 40, 60, 80, 90])
def test_a_1khz_tone_is_as_loud_as_its_phon(phon):
    assert iso226_spl(1000.0, phon)[0] == pytest.approx(phon, abs=0.05)


def test_known_contour_values():
    # ISO 226:2003, 40 phon: 99.85 dB at 20 Hz (the value usually quoted from the standard).
    assert iso226_spl(20.0, 40)[0] == pytest.approx(99.85, abs=0.1)
    low = iso226_spl(ISO_FREQS[:10], 40)
    assert np.all(np.diff(low) < 0)                       # bass needs more SPL the lower it goes


def test_interpolation_passes_through_the_table_and_is_smooth():
    exact = iso226_spl(ISO_FREQS, 60)
    fine = iso226_spl(np.geomspace(20, 12500, 2000), 60)
    assert np.all(np.isfinite(fine)) and np.min(fine) > np.min(exact) - 3 and np.max(fine) < np.max(exact) + 0.01
    assert iso226_spl(ISO_FREQS[5], 60)[0] == pytest.approx(exact[5], abs=1e-9)


@pytest.mark.parametrize("freqs, phon, message", [
    (19.0, 40, "freqs"), (13000.0, 40, "freqs"), (np.nan, 40, "freqs"), (100.0, 91, "phon"), (100.0, -1, "phon"),
])
def test_iso226_rejects_out_of_range(freqs, phon, message):
    with pytest.raises(ValueError, match=message):
        iso226_spl(freqs, phon)


def test_compensation_is_zero_at_the_reference_and_at_1khz():
    assert np.allclose(compensation_db(GRID[GRID < 12500], 80, 80), 0.0)
    for listening in (30, 50, 70):
        assert compensation_db(1000.0, listening, 80)[0] == pytest.approx(0.0, abs=0.05)


def test_compensation_grows_as_the_volume_drops():
    c = [compensation_db(np.array([40.0, 100.0]), listening, 80) for listening in (70, 60, 40)]
    assert 0 < c[0][1] < c[1][1] < c[2][1] and np.all(np.array(c)[:, 0] > np.array(c)[:, 1])
    assert compensation_db(100.0, 60, 80)[0] == pytest.approx(6.2, abs=0.1)     # documented


# --- plan ----------------------------------------------------------------------------------------------

def test_full_volume_needs_nothing():
    p = plan(LoudnessSpec(), 0.0)
    assert p.eq.filters == [] and p.harmonics_extra_db == 0 and p.boost_ceiling_db == 0 and p.fit_error_db == 0


@pytest.mark.parametrize("volume", [-5, -10, -20, -30, -40, -60])
def test_eq_follows_the_target_within_headroom(volume):
    p = plan(LoudnessSpec(), volume)
    # Q is fixed (Web Audio); where the 15 dB ceiling cuts the curve (-60) two shelves follow it less closely
    assert p.fit_error_db < (0.6 if volume >= -40 else 1.5)
    full = GRID >= 60
    # fit_error_db is measured on the fit grid; a finer grid sees the same within a few hundredths
    assert np.max(np.abs(eq_db(p)[full] - p.target_db(GRID)[full])) == pytest.approx(p.fit_error_db, abs=0.03)
    assert p.eq.max_gain_db(p.sample_rate) <= p.boost_ceiling_db + 1e-9
    assert p.boost_ceiling_db == min(15.0, -volume)
    assert volume + p.eq.max_gain_db(p.sample_rate) <= 1e-9        # never louder than full volume


def test_target_holds_below_the_cutoff_and_is_bass_only():
    p = plan(LoudnessSpec(speaker_cutoff_hz=80), -20)
    t = p.target_db(np.array([20.0, 40.0, 79.0, 80.0, 1001.0, 5000.0, 10000.0]))
    assert t[0] == t[1] == t[2] == pytest.approx(t[3]) and t[3] > 5
    assert t[4] == 0 and t[5] == 0 and t[6] == 0
    assert compensation_db(10000.0, p.listening_phon, 80)[0] > 1      # the curve asks for treble; the target ignores it
    assert abs(eq_db(p, np.array([2000.0]))[0]) < 0.5


def test_ceiling_limits_the_boost():
    p = plan(LoudnessSpec(max_boost_db=4), -40)
    assert p.boost_ceiling_db == 4 and p.eq.max_gain_db(p.sample_rate) <= 4 + 1e-9
    small = plan(LoudnessSpec(), -3)                     # ceiling = 3 dB, below what the curve asks at 20 Hz
    assert small.boost_ceiling_db == 3 and small.eq.max_gain_db(small.sample_rate) <= 3 + 1e-9


def test_plans_change_smoothly_with_the_volume():
    spec = LoudnessSpec()
    previous = eq_db(plan(spec, -1))
    for v in range(-2, -61, -1):
        now = eq_db(plan(spec, v))
        assert np.max(np.abs(now - previous)) < 1.0, v
        previous = now


def test_very_low_volume_is_held_at_20_phon():
    spec = LoudnessSpec()
    a, b = plan(spec, -60), plan(spec, -75)
    assert b.listening_phon == 5 and a.listening_phon == 20
    assert np.allclose(eq_db(a), eq_db(b)) and a.harmonics_extra_db == b.harmonics_extra_db


def test_harmonics_take_the_deficit_below_the_cutoff():
    spec = LoudnessSpec()
    extras = [plan(spec, v).harmonics_extra_db for v in (-10, -20, -40)]
    assert 0 < extras[0] < extras[1] < extras[2]
    p = plan(spec, -20)
    need = compensation_db(spec.f0_hz, p.listening_phon, 80)[0]
    have = eq_db(p, np.array([2.5 * spec.f0_hz]))[0]
    assert p.harmonics_extra_db == pytest.approx(need - have, abs=1e-3)
    assert plan(LoudnessSpec(harmonics_tracking=0.5), -20).harmonics_extra_db == pytest.approx(extras[1] / 2, abs=1e-3)
    assert plan(LoudnessSpec(harmonics_tracking=0), -20).harmonics_extra_db == 0


def test_shelves_use_the_web_audio_slope():
    for f in plan(LoudnessSpec(), -25).eq.filters:
        assert f.kind == "low_shelf" and f.q == pytest.approx(1 / np.sqrt(2))


def test_more_sections_fit_at_least_as_well():
    one, three = plan(LoudnessSpec(sections=1), -30), plan(LoudnessSpec(sections=3), -30)
    assert len(one.eq.filters) == 1 and len(three.eq.filters) == 3
    assert three.fit_error_db <= plan(LoudnessSpec(), -30).fit_error_db + 0.05 < one.fit_error_db


def test_disabled_spec_gives_a_flat_plan():
    p = plan(LoudnessSpec(enabled=False), -30)
    assert p.eq.filters == [] and p.harmonics_extra_db == 0 and np.all(p.target_db(GRID) == 0)


def test_plan_is_json_ready():
    p = plan(LoudnessSpec(reference_phon=83), -25, 44100)
    data = json.loads(json.dumps(p.to_dict()))
    assert data["listening_phon"] == 58 and data["sample_rate"] == 44100 and len(data["eq"]["filters"]) == 2
    assert LoudnessSpec.from_dict(data["spec"]) == p.spec
    assert isinstance(p, CompensationPlan)


# --- applying it -----------------------------------------------------------------------------------------

def band_db(x, lo, hi):
    spec = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(x.size, 1 / FS)
    return 10 * np.log10(np.sum(spec[(f >= lo) & (f < hi)]))


def test_apply_is_volume_then_eq():
    noise = pink_noise(seconds=4)
    p = plan(LoudnessSpec(), -20)
    out = apply(noise, p).samples[:, 0]
    x = noise.samples[:, 0]
    assert band_db(out, 900, 1100) - band_db(x, 900, 1100) == pytest.approx(-20 + eq_db(p, np.array([1000.0]))[0], abs=0.3)
    assert band_db(out, 90, 110) - band_db(x, 90, 110) == pytest.approx(-20 + eq_db(p, np.array([100.0]))[0], abs=0.3)
    flat = apply(noise, plan(LoudnessSpec(), 0.0))
    assert np.array_equal(flat.samples, noise.samples)


def test_apply_checks_its_inputs():
    p = plan(LoudnessSpec(), -10)
    with pytest.raises(ValueError, match="AudioBuffer"):
        apply(np.zeros(10), p)
    with pytest.raises(ValueError, match="CompensationPlan"):
        apply(AudioBuffer(np.zeros((10, 1)), FS), LoudnessSpec())
    with pytest.raises(ValueError, match="44100"):
        apply(AudioBuffer(np.zeros((10, 1)), 44100), p)


@pytest.mark.parametrize("make", [
    lambda: VirtualBassSpec(), lambda: SpectralBassSpec(transient_restore=1.0), lambda: HybridBassSpec(),
])
def test_with_harmonics_raises_the_gain(make):
    p = plan(LoudnessSpec(), -30)
    original = make()
    raised = with_harmonics(original, p)
    inner = (lambda s: s.spectral) if isinstance(original, HybridBassSpec) else (lambda s: s)
    assert inner(raised).harmonics_gain_db == pytest.approx(inner(original).harmonics_gain_db + p.harmonics_extra_db)
    assert type(raised) is type(original)


def test_with_harmonics_respects_the_gain_limit_and_checks_inputs():
    p = plan(LoudnessSpec(), -60)
    top = with_harmonics(VirtualBassSpec(harmonics_gain_db=MAX_HARMONICS_GAIN_DB - 1), p)
    assert top.harmonics_gain_db == MAX_HARMONICS_GAIN_DB
    with pytest.raises(ValueError, match="bass_spec"):
        with_harmonics(LoudnessSpec(), p)
    with pytest.raises(ValueError, match="CompensationPlan"):
        with_harmonics(VirtualBassSpec(), "plan")


# --- spec validation --------------------------------------------------------------------------------------

@pytest.mark.parametrize("field, value", [
    ("reference_phon", 39), ("reference_phon", 91), ("speaker_cutoff_hz", 20), ("speaker_cutoff_hz", 300),
    ("bass_min_hz", 10), ("max_boost_db", -1), ("max_boost_db", 31), ("sections", 0), ("sections", 5),
    ("sections", 2.5), ("harmonics_tracking", 1.5), ("enabled", 1), ("reference_phon", True),
])
def test_spec_rejects_bad_values(field, value):
    with pytest.raises(ValueError, match=field):
        LoudnessSpec(**{field: value})


def test_bass_min_must_be_below_the_cutoff():
    with pytest.raises(ValueError, match="bass_min_hz"):
        LoudnessSpec(speaker_cutoff_hz=60, bass_min_hz=60)


@pytest.mark.parametrize("data, message", [([], "JSON object"), ({"ref": 80}, "unknown")])
def test_from_dict_explains_what_is_wrong(data, message):
    with pytest.raises(ValueError, match=message):
        LoudnessSpec.from_dict(data)


@pytest.mark.parametrize("args, message", [
    ((LoudnessSpec(), 1.0), "volume_db"), ((LoudnessSpec(), -81.0), "volume_db"), (("spec", -10), "LoudnessSpec"),
    ((LoudnessSpec(), -10, 3000), "sample_rate"), ((LoudnessSpec(), -10, 48000.5), "sample_rate"),
])
def test_plan_rejects_bad_arguments(args, message):
    with pytest.raises(ValueError, match=message):
        plan(*args)