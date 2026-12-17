import json

import numpy as np
import pytest

import backend.dsp.hybrid_bass as hb
from backend.dsp.audio_engine import AudioBuffer
from backend.dsp.filters import FilterChain, FilterSpec
from backend.dsp.hybrid_bass import HybridBassReport, HybridBassSpec, attack_weight, generate_harmonics, hybrid_bass
from backend.dsp.spectral_bass import SpectralBassSpec, generate_harmonics as spectral_harmonics, onset_mask, spectral_bass
from backend.dsp.virtual_bass import VirtualBassSpec, generate_harmonics as nld_harmonics, path_offset_samples, virtual_bass
from signal_helpers import FS, advance, envelope, kick_track, off_series_db, tones

GAIN0 = dict(harmonics_gain_db=0.0, upper_hz=320.0)


def spec(**spectral):
    return HybridBassSpec(spectral=SpectralBassSpec(transient_restore=1.0, **spectral))


def kick_over_held_note(note_amp, seconds=8):
    kick, onsets = kick_track(seconds=seconds)
    t = np.arange(kick.frames) / FS
    return AudioBuffer((kick.samples[:, 0] + note_amp * np.sin(2 * np.pi * 45 * t))[:, None], FS), onsets


def contour(h, onsets, shift, at_ms=(5, 20, 50, 100, 200)):
    """Median harmonic level (dB) at times after the hit, relative to the 50 ms before it."""
    e = envelope(advance(h, shift), ms=5.0)
    rows = []
    for i in onsets[1:-1]:
        ref = np.sqrt(np.mean(e[i - int(0.05 * FS): i - int(0.005 * FS)] ** 2)) + 1e-12
        rows.append([20 * np.log10(e[i + int(ms * FS / 1000)] / ref + 1e-12) for ms in at_ms])
    return np.median(rows, axis=0)


# --- the two ends are the two existing processors -------------------------------------------

@pytest.mark.parametrize("weight, other", [(1.0, "nld"), (0.0, "spectral")])
def test_weight_one_is_virtual_bass_and_zero_is_spectral_bass(monkeypatch, weight, other):
    kick, _ = kick_track(seconds=3)
    boost = FilterChain([FilterSpec("low_shelf", 100.0, gain_db=6.0, q=0.7)])
    s = spec()
    monkeypatch.setattr(hb, "attack_weight", lambda source, fs, a, f, context=(): np.full(source.size, weight))
    for b in (None, boost):
        y = hybrid_bass(kick, s, b)[0].samples
        ref = (virtual_bass(kick, s.spectral.as_virtual_bass(), b)[0] if other == "nld"
               else spectral_bass(kick, s.spectral, b)[0]).samples
        assert np.array_equal(y, ref)


def test_harmonics_are_the_weighted_sum(monkeypatch):
    kick, _ = kick_track(seconds=3)
    s = spec(**GAIN0)
    ramp = np.linspace(0.0, 1.0, kick.frames)
    monkeypatch.setattr(hb, "attack_weight", lambda source, fs, a, f, context=(): ramp)
    h = generate_harmonics(kick, s).samples[:, 0]
    nld = nld_harmonics(kick, s.spectral.as_virtual_bass())[1].samples[:, 0]
    spc = spectral_harmonics(kick, s.spectral)[1].samples[:, 0]
    assert np.allclose(h, ramp * nld + (1 - ramp) * spc, atol=1e-12)


# --- the attack weight ----------------------------------------------------------------------------

def faded_tone(freq, start_s, seconds=3, amp=0.3):
    t = np.arange(int(seconds * FS)) / FS
    return amp * np.clip((t - start_s) / 0.005, 0, 1) * np.sin(2 * np.pi * freq * t)


def test_weight_holds_for_the_attack_then_fades():
    x = faded_tone(50, 1.0)
    a = attack_weight(x, FS, 60.0, 30.0)
    assert np.all(a[: int(0.95 * FS)] == 0)                       # nothing before the onset
    assert np.all(a[int(1.03 * FS): int(1.05 * FS)] > 0.999)       # on during the attack
    assert np.all(a[int(1.20 * FS):] == 0)                         # back to spectral after hold + fade
    longer = attack_weight(x, FS, 150.0, 30.0)
    assert longer[int(1.12 * FS)] > 0.999 and a[int(1.12 * FS)] < longer[int(1.12 * FS)] - 0.5


def test_weight_is_shorter_than_the_restoration_mask():
    x = faded_tone(50, 1.0)
    a, m = attack_weight(x, FS, 60.0, 30.0), onset_mask(x, FS, 8192)
    assert np.count_nonzero(a) < 0.5 * np.count_nonzero(m)
    assert np.all(a[m == 0] == 0)                                  # never where restoration would not act


def test_weight_sees_onsets_in_context_bands_and_ignores_empty_ones():
    source, context = faded_tone(50, 0.5), faded_tone(200, 2.0)
    a = attack_weight(source, FS, 60.0, 30.0, (context,))
    assert a[int(0.53 * FS)] > 0.99 and a[int(2.03 * FS)] > 0.99
    clicks = np.zeros_like(source)
    clicks[np.arange(int(1.0 * FS), source.size, int(0.5 * FS))] = 1e-7      # 130 dB down
    assert np.array_equal(attack_weight(source, FS, 60.0, 30.0, (clicks,)), attack_weight(source, FS, 60.0, 30.0))


def test_weight_of_silence_is_zero():
    assert np.all(attack_weight(np.zeros(FS), FS, 60.0, 30.0) == 0)


# --- what it does to music-like signals ---------------------------------------------------------

def test_kick_starts_like_the_nld_and_decays_like_it():
    kick, onsets = kick_track(seconds=6)
    s = spec(**GAIN0)
    vb = s.spectral.as_virtual_bass()
    shift = path_offset_samples(vb, FS)
    nld = contour(nld_harmonics(kick, vb)[1].samples[:, 0], onsets, shift)
    tr = contour(spectral_harmonics(kick, s.spectral)[1].samples[:, 0], onsets, shift)
    hyb = contour(generate_harmonics(kick, s).samples[:, 0], onsets, shift)
    assert hyb[0] > tr[0] + 3 and hyb[0] >= nld[0]                 # harder start than spectral
    assert abs(hyb[-1] - nld[-1]) < 1.5 and hyb[-1] < tr[-1] - 1   # tail like the NLD


def test_held_notes_stay_spectral():
    x = tones((35.0, 52.5), (0.3, 0.3), seconds=12)
    s = spec(**GAIN0)
    hyb = off_series_db(generate_harmonics(x, s).samples[:, 0], (35.0, 52.5), FS, 11 * FS)
    spc = off_series_db(spectral_harmonics(x, s.spectral)[1].samples[:, 0], (35.0, 52.5), FS, 11 * FS)
    nld = off_series_db(nld_harmonics(x, s.spectral.as_virtual_bass())[1].samples[:, 0], (35.0, 52.5), FS, 11 * FS)
    assert hyb == pytest.approx(spc, abs=0.05) and hyb < nld - 40


def test_wide_detection_brings_the_nld_in_over_a_held_note():
    x, onsets = kick_over_held_note(0.3)
    bass, wide = spec(**GAIN0), spec(onset_detector="wide", **GAIN0)
    shift = path_offset_samples(bass.spectral.as_virtual_bass(), FS)
    b = contour(generate_harmonics(x, bass).samples[:, 0], onsets, shift)
    w = contour(generate_harmonics(x, wide).samples[:, 0], onsets, shift)
    assert w[1] > b[1] + 3                                        # 20 ms after the hit
    assert hybrid_bass(x, wide)[1].nld_fraction > 2 * hybrid_bass(x, bass)[1].nld_fraction


# --- buffers, channels, bypass, report ---------------------------------------------------------------

def test_channels_are_independent_and_mono_matches_stereo():
    kick, _ = kick_track(seconds=3)
    stereo = AudioBuffer(np.column_stack([kick.samples[:, 0], np.zeros(kick.frames)]), FS)
    h = generate_harmonics(stereo, spec()).samples
    assert np.max(np.abs(h[:, 0])) > 0.01 and np.all(h[:, 1] == 0)
    assert np.allclose(h[:, 0], generate_harmonics(kick, spec()).samples[:, 0], atol=1e-12)


def test_disabled_spec_bypasses_at_an_incompatible_rate():
    x = AudioBuffer(np.random.default_rng(0).standard_normal((8000, 1)) * 0.1, 8000)
    off = HybridBassSpec(spectral=SpectralBassSpec(enabled=False, fft_size=2048, cutoff_hz=30))
    out, rep = hybrid_bass(x, off)
    assert out is x and rep.bypassed and np.all(generate_harmonics(x, off).samples == 0)
    bad = HybridBassSpec(spectral=SpectralBassSpec(fft_size=2048, cutoff_hz=30))
    for call in (lambda: hybrid_bass(x, bad), lambda: generate_harmonics(AudioBuffer(np.zeros((0, 1)), 8000), bad)):
        with pytest.raises(ValueError, match="bins"):
            call()


def test_stereo_weight_is_linked_unless_asked_otherwise(monkeypatch):
    kick, _ = kick_track(seconds=4)
    note = 0.05 * np.sin(2 * np.pi * 45 * np.arange(kick.frames) / FS)
    x = AudioBuffer(np.column_stack([kick.samples[:, 0] + note, note]), FS)   # kick on the left only
    seen = []
    real = hb.attack_weight

    def spy(source, fs, a, f, context=()):
        w = real(source, fs, a, f, context)
        seen.append((np.ndim(source), w))
        return w

    monkeypatch.setattr(hb, "attack_weight", spy)
    linked = hybrid_bass(x, spec())[1]
    assert [d for d, _ in seen] == [2]                     # one weight from both channels
    seen.clear()
    alone = hybrid_bass(x, HybridBassSpec(spectral=SpectralBassSpec(transient_restore=1.0,
                                                                    link_transients=False)))[1]
    assert [d for d, _ in seen] == [1, 1]                  # one per channel
    after_start = slice(int(0.3 * FS), None)               # the note's own start is an onset
    assert seen[1][1][after_start].max() == 0 < seen[0][1][after_start].max()
    assert linked.nld_fraction > alone.nld_fraction        # linked: the right side follows the hits
    mirrored = AudioBuffer(x.samples[:, ::-1].copy(), FS)  # the same with the kick on the right
    assert hybrid_bass(mirrored, spec())[1].nld_fraction == linked.nld_fraction


def test_bypass_silence_and_short_buffers():
    kick, _ = kick_track(seconds=2)
    off = HybridBassSpec(spectral=SpectralBassSpec(enabled=False))
    out, rep = hybrid_bass(kick, off)
    assert out is kick and rep.bypassed and rep.nld_fraction is None and rep.output_true_peak_dbtp is None
    assert np.all(generate_harmonics(kick, off).samples == 0)
    empty = AudioBuffer(np.zeros((0, 2)), FS)
    out, rep = hybrid_bass(empty, spec())
    assert out.frames == 0 and not rep.bypassed and rep.harmonics_rms_dbfs is None
    assert generate_harmonics(empty, spec()).frames == 0
    silent, rep = hybrid_bass(AudioBuffer(np.zeros((FS, 1)), FS), spec())
    assert np.all(silent.samples == 0) and rep.nld_fraction == 0.0 and rep.output_true_peak_dbtp is None
    for n in (1, 100, 5000):
        out, rep = hybrid_bass(AudioBuffer(np.full((n, 1), 0.1), FS), spec())
        assert out.frames == n and np.all(np.isfinite(out.samples))


def test_nld_fraction_counts_only_the_real_input():
    n = int(0.6 * FS)
    t = np.arange(n) / FS
    hit = np.where(t >= 0.57, 0.6 * np.sin(2 * np.pi * 50 * (t - 0.57)), 0.0)   # weight runs past the end
    s = spec()
    shift = path_offset_samples(s.spectral.as_virtual_bass(), FS)
    padded = np.concatenate([hit, np.zeros(shift)])
    bass = spectral_harmonics(AudioBuffer(padded[:, None], FS), s.spectral)[0].samples[:, 0]
    a = attack_weight(bass, FS, s.attack_ms, s.fade_ms)
    rep = hybrid_bass(AudioBuffer(hit[:, None], FS), s)[1]
    assert rep.nld_fraction == round(np.count_nonzero(a[:n]) / n, 4)
    assert rep.nld_fraction != round(np.count_nonzero(a) / n, 4)


def test_report_is_json_ready_and_spec_roundtrips():
    kick, _ = kick_track(seconds=2)
    s = HybridBassSpec(spectral=SpectralBassSpec(fft_size=16384, transient_restore=0.5), attack_ms=80, fade_ms=20)
    out, rep = hybrid_bass(kick, s)
    assert isinstance(rep, HybridBassReport) and rep.added_latency_samples == 0 and out.frames == kick.frames
    data = json.loads(json.dumps(rep.to_dict()))
    assert HybridBassSpec.from_dict(data["spec"]) == s
    assert HybridBassSpec.from_dict({}) == HybridBassSpec()
    assert HybridBassSpec().spectral.transient_restore == 1.0 and HybridBassSpec().enabled


@pytest.mark.parametrize("field, value", [
    ("attack_ms", 5), ("attack_ms", 301), ("attack_ms", True), ("fade_ms", 1), ("fade_ms", 151),
    ("fade_ms", "30"), ("spectral", {"cutoff_hz": 80}), ("spectral", None),
])
def test_spec_rejects_bad_values(field, value):
    with pytest.raises(ValueError, match=field):
        HybridBassSpec(**{field: value})


@pytest.mark.parametrize("data, message", [
    ([], "JSON object"), ({"attack": 60}, "unknown"), ({"spectral": {"fft": 1}}, "unknown spectral"),
])
def test_from_dict_explains_what_is_wrong(data, message):
    with pytest.raises(ValueError, match=message):
        HybridBassSpec.from_dict(data)


def test_rejects_wrong_argument_types():
    kick, _ = kick_track(seconds=1)
    with pytest.raises(ValueError, match="AudioBuffer"):
        hybrid_bass(kick.samples, spec())
    with pytest.raises(ValueError, match="HybridBassSpec"):
        hybrid_bass(kick, SpectralBassSpec())
    with pytest.raises(ValueError, match="FilterChain"):
        hybrid_bass(kick, spec(), boost="shelf")
    with pytest.raises(ValueError, match="fft_size"):
        generate_harmonics(AudioBuffer(np.zeros((10, 1)), 8000), HybridBassSpec(
            spectral=SpectralBassSpec(fft_size=2048, cutoff_hz=30)))