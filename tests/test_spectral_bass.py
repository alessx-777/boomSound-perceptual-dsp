import json
import time
import tracemalloc

import numpy as np
import pytest

from backend.dsp.audio_engine import AudioBuffer
from backend.dsp.filters import FilterChain, FilterSpec
import backend.dsp.spectral_bass as sb
from backend.dsp.spectral_bass import (
    FFT_SIZES, TR_GAIN_DB, SpectralBassReport, SpectralBassSpec, generate_harmonics, onset_bands, onset_mask,
    spectral_bass, transient_gain, window_response,
)
from backend.dsp.virtual_bass import VirtualBassSpec, generate_harmonics as nld_harmonics, path_offset_samples
from signal_helpers import (
    FS, advance, envelope, kick_track, level_at, off_series_db, pink_noise, rel_db, sine, strongest_in_band,
    tones,
)

GAIN0 = dict(harmonics_gain_db=0.0)


def harmonics(x, **spec):
    return generate_harmonics(x, SpectralBassSpec(**spec))[1].samples[:, 0]


# --- window maths ------------------------------------------------------------------

@pytest.mark.parametrize("size", [2048, 8192])
@pytest.mark.parametrize("delta", [0.0, 0.25, 0.5, 1.0, 1.5, -0.7, 1e-13])
def test_window_response_is_exact(size, delta):
    m = np.arange(size) - size // 2
    w = 0.5 + 0.5 * np.cos(2 * np.pi * m / size)
    direct = abs(np.sum(w * np.exp(-2j * np.pi * delta * m / size)))
    assert float(window_response(delta, size)) == pytest.approx(direct, rel=1e-9)


def test_window_response_needs_no_table():
    tracemalloc.start()
    window_response(0.37, 32768)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 100_000   # bytes; the old table was ~200 MB at this size


# --- same timbre as the NLD on isolated sines -------------------------------------------

@pytest.mark.parametrize("nld", ["full_wave", "arctan", "mixed"])
@pytest.mark.parametrize("f0", [33.3, 47.3, 61.9])
def test_matches_nld_harmonics_on_isolated_sines(nld, f0):
    x = sine(f0, seconds=4)
    spectral = harmonics(x, nld=nld)[FS:-FS]
    nld_h = nld_harmonics(x, VirtualBassSpec(nld=nld))[1].samples[FS:-FS, 0]
    ref = max(level_at(nld_h, k * f0, skip=0) for k in (2, 3))
    for k in range(2, 6):
        if k * f0 > 300:
            break
        a, b = level_at(spectral, k * f0, skip=0), level_at(nld_h, k * f0, skip=0)
        if rel_db(b, ref) > -40:   # compare harmonics that matter
            assert rel_db(a, b) == pytest.approx(0.0, abs=0.3)


@pytest.mark.parametrize("f0", [20.2, 23.7, 47.3, 79.5])
def test_harmonic_frequencies_are_exact_near_band_edges(f0):
    # 20.2 Hz sits in the bin below bass_min (20 Hz): it used to be lost.
    h = harmonics(sine(f0, seconds=6), **GAIN0)[FS:-FS]
    peak = strongest_in_band(h, 80, 320, skip=0)
    k = round(peak / f0)
    assert peak / k == pytest.approx(f0, abs=0.05)


@pytest.mark.parametrize("f0", [14.0, 95.0])
def test_notes_outside_the_band_get_no_harmonics(f0):
    h = harmonics(sine(f0, seconds=3), **GAIN0)
    assert 20 * np.log10(max(h[FS:-FS].std(), 1e-300)) < -60


def test_single_tone_is_clean():
    h = harmonics(sine(47.3, amp=0.3, seconds=12), **GAIN0)
    assert off_series_db(h, (47.3,), FS, 11 * FS) < -80   # measured -88 dB


# --- two notes ---------------------------------------------------------------------------

@pytest.mark.parametrize("f2, level, size, limit", [
    (60.0, 0.3, 8192, -25.0),       # 20 Hz apart: separated
    (60.0, 0.03, 8192, -25.0),      # second note 20 dB down
    (52.5, 0.3, 16384, -50.0),      # a fifth at 16384
])
def test_separated_notes_have_little_intermodulation(f2, level, size, limit):
    h = harmonics(tones((40.0 if f2 != 52.5 else 35.0, f2), (0.3, level), seconds=12), fft_size=size, **GAIN0)
    f1 = 40.0 if f2 != 52.5 else 35.0
    assert off_series_db(h, (f1, f2), FS, 11 * FS) < limit


def test_notes_closer_than_the_resolution_merge():
    h = harmonics(tones((40.0, 42.0), (0.3, 0.3), seconds=12), **GAIN0)
    assert off_series_db(h, (40.0, 42.0), FS, 11 * FS) > -3   # documented limit


def test_longer_fft_separates_closer_notes():
    x = tones((40.0, 48.0), (0.3, 0.3), seconds=12)
    short = off_series_db(harmonics(x, fft_size=8192, **GAIN0), (40.0, 48.0), FS, 11 * FS)
    long = off_series_db(harmonics(x, fft_size=16384, **GAIN0), (40.0, 48.0), FS, 11 * FS)
    assert long < short - 10   # measured -2.7 vs -24.1 dB


def test_far_better_than_the_nld_on_two_notes():
    x = tones((35.0, 52.5), (0.3, 0.3), seconds=12)
    nld_h = nld_harmonics(x, VirtualBassSpec(**GAIN0))[1].samples[:, 0]
    spectral = harmonics(x, **GAIN0)
    assert off_series_db(spectral, (35.0, 52.5), FS, 11 * FS) < off_series_db(nld_h, (35.0, 52.5), FS, 11 * FS) - 30


# --- moving pitch ----------------------------------------------------------------------------

def _instantaneous_track(y, lo, hi, win=8192, hop=2048):
    peaks = []
    for s in range(0, y.size - win, hop):
        seg = y[s: s + win] * np.hanning(win)
        spec = np.abs(np.fft.rfft(seg, 8 * win))
        f = np.fft.rfftfreq(8 * win, 1 / FS)
        band = (f >= lo) & (f <= hi)
        peaks.append((s + win / 2, f[band][np.argmax(spec[band])]))
    return np.array(peaks)


def test_sweep_is_tracked_without_dropouts():
    t = np.arange(FS * 4) / FS
    f_inst = 30 + 10 * t                                   # 30 -> 70 Hz in 4 s
    x = AudioBuffer(0.4 * np.sin(2 * np.pi * np.cumsum(f_inst) / FS), FS)
    h = harmonics(x, nld="full_wave", **GAIN0)             # even only: 2nd harmonic dominates
    env = envelope(h, ms=50)
    steady = env[FS: 3 * FS]
    assert steady.min() > 0.25 * np.median(steady)         # no dropout deeper than 12 dB
    track = _instantaneous_track(h, 60, 150)
    times = track[:, 0] / FS
    inside = (times > 1.0) & (times < 3.0)
    expected = 2 * (30 + 10 * times[inside])
    assert np.max(np.abs(track[inside, 1] - expected)) < 3.0   # Hz, at the 2nd harmonic


def test_vibrato_keeps_a_steady_level():
    t = np.arange(FS * 4) / FS
    f_inst = 45 + 2 * np.sin(2 * np.pi * 5 * t)
    x = AudioBuffer(0.4 * np.sin(2 * np.pi * np.cumsum(f_inst) / FS), FS)
    env = envelope(harmonics(x, **GAIN0), ms=50)[FS: 3 * FS]
    assert np.std(env) / np.mean(env) < 0.2


def test_note_change_moves_the_harmonics():
    t = np.arange(FS * 3) / FS
    x = AudioBuffer(np.where(t < 1.5, 0.4 * np.sin(2 * np.pi * 40 * t), 0.4 * np.sin(2 * np.pi * 55 * t)), FS)
    h = harmonics(x, nld="full_wave", **GAIN0)
    before, after = h[int(0.5 * FS): int(1.2 * FS)], h[int(2.0 * FS): int(2.8 * FS)]
    assert rel_db(level_at(after, 80, skip=0), level_at(after, 110, skip=0)) < -30   # old note gone
    assert rel_db(level_at(before, 110, skip=0), level_at(before, 80, skip=0)) < -30  # new one not early


# --- transients ----------------------------------------------------------------------------------

def test_transients_are_slower_than_the_nld():
    # Documented: on a kick the spectral harmonics reach half level ~40 ms after the hit.
    kick, onsets = kick_track(seconds=4)
    vb = VirtualBassSpec(**GAIN0)
    shift = path_offset_samples(vb, FS)

    def attack_ms(h):
        env = envelope(advance(h, shift))
        times = []
        for i in onsets[1:-1]:
            seg = env[i: i + int(0.3 * FS)]
            times.append(1000 * np.argmax(seg >= 0.5 * seg.max()) / FS)
        return float(np.median(times))

    nld_attack = attack_ms(nld_harmonics(kick, vb)[1].samples[:, 0])
    spectral_attack = attack_ms(harmonics(kick, **GAIN0))
    assert nld_attack < 5 and spectral_attack > 20


# --- transient restoration ----------------------------------------------------------------------

def kick_stats(h, onsets, shift):
    """Median (attack to 50 % ms, time to peak ms, energy in the 100 ms before the hit dB)."""
    y = advance(h, shift)
    env = envelope(y)
    att, peak, pre = [], [], []
    for i in onsets[1:-1]:
        seg = env[i: i + int(0.3 * FS)]
        att.append(1000 * np.argmax(seg >= 0.5 * seg.max()) / FS)
        peak.append(1000 * np.argmax(seg) / FS)
        before = np.sum(y[i - int(0.1 * FS): i - int(0.002 * FS)] ** 2)
        pre.append(10 * np.log10(max(before, 1e-300) / np.sum(y[i: i + int(0.3 * FS)] ** 2)))
    return float(np.median(att)), float(np.median(peak)), float(np.median(pre))


@pytest.mark.parametrize("size", [8192, 16384])
def test_restoration_gives_back_the_attack(size):
    kick, onsets = kick_track(seconds=6)
    vb = VirtualBassSpec(**GAIN0)
    shift = path_offset_samples(vb, FS)
    nld = kick_stats(nld_harmonics(kick, vb)[1].samples[:, 0], onsets, shift)
    off = kick_stats(harmonics(kick, fft_size=size, **GAIN0), onsets, shift)
    on = kick_stats(harmonics(kick, fft_size=size, transient_restore=1.0, **GAIN0), onsets, shift)
    half = kick_stats(harmonics(kick, fft_size=size, transient_restore=0.5, **GAIN0), onsets, shift)
    assert off[0] > 15 and on[0] < 5                  # attack: smeared -> immediate
    assert abs(on[1] - nld[1]) < abs(off[1] - nld[1]) - 15   # peak much closer to the NLD's
    assert on[2] < off[2] - 5                         # less energy before the hit
    assert on[0] < half[0] < off[0]                   # strength is a continuous control


@pytest.mark.parametrize("freqs, amps", [((35.0, 52.5), (0.3, 0.3)), ((40.0, 60.0), (0.3, 0.075))])
def test_restoration_leaves_steady_notes_alone(freqs, amps):
    x = tones(freqs, amps, seconds=12)
    off = harmonics(x, **GAIN0)
    on = harmonics(x, transient_restore=1.0, **GAIN0)
    mid = slice(2 * FS, 10 * FS)
    assert np.max(np.abs(on[mid] - off[mid])) < 1e-9 * np.max(np.abs(off))
    assert off_series_db(on, freqs, FS, 11 * FS) == pytest.approx(off_series_db(off, freqs, FS, 11 * FS), abs=0.05)


def test_onset_gating_is_what_keeps_intermodulation_low(monkeypatch):
    # Without the mask (gain everywhere) the beating of two notes reaches their harmonics.
    x = tones((35.0, 52.5), (0.3, 0.3), seconds=12)
    gated = off_series_db(harmonics(x, transient_restore=1.0, **GAIN0), (35.0, 52.5), FS, 11 * FS)
    monkeypatch.setattr(sb, "onset_mask", lambda source, fs, size, context=(): np.ones_like(source))
    everywhere = off_series_db(harmonics(x, transient_restore=1.0, **GAIN0), (35.0, 52.5), FS, 11 * FS)
    assert gated < -40 and everywhere > gated + 20


def test_onset_mask_covers_the_smearing_around_a_hit():
    size, n0 = 8192, 2 * FS
    t = np.arange(4 * FS) / FS
    fade = np.clip((np.arange(t.size) - n0) / (0.005 * FS), 0.0, 1.0)     # 5 ms fade-in, like a real hit
    x = 0.5 * fade * np.sin(2 * np.pi * 50 * t)
    m = onset_mask(x, FS, size)
    assert m[n0 + 500] == pytest.approx(1.0)
    assert np.all(m[n0 - size // 2 + 1000: n0 + int(1.5 * size) - 1000] > 0.99)   # pre-echo .. smearing
    assert np.all(m[: n0 - size // 2 - 1000] == 0) and np.all(m[n0 + int(1.5 * size) + 2000:] == 0)


@pytest.mark.parametrize("rise_db, fires", [(0.0, False), (3.0, False), (20.0, True)])
def test_onset_needs_a_real_rise(rise_db, fires):
    t = np.arange(3 * FS) / FS
    level = np.where(t < 1.5, 0.1, 0.1 * 10 ** (rise_db / 20))
    m = onset_mask(level * np.sin(2 * np.pi * 50 * t), FS, 8192)
    assert bool(m[int(1.5 * FS): int(1.6 * FS)].max() > 0.9) is fires
    assert np.all(m[int(0.6 * FS): int(1.3 * FS)] == 0)   # steady part after the first onset


def test_onset_mask_of_silence_is_zero():
    assert np.all(onset_mask(np.zeros(FS), FS, 8192) == 0)


@pytest.mark.parametrize("n", [1, 50, 3000, 20000])
@pytest.mark.parametrize("width, gap", [(1, 0), (7, 0), (480, 0), (7200, 480), (480, 480), (100, 300)])
def test_running_maxima_are_exact(n, width, gap):
    e = np.random.default_rng(n + width).random(n)
    past, future = sb._past_max(e, width, gap), sb._future_max(e, width)
    for i in sorted({0, 1, n // 2, n - 1} & set(range(n))):
        lo, hi = max(0, i - width), max(0, i - gap)
        assert past[i] == (e[lo:hi].max() if hi > lo else 0.0)
        f = e[i + 1: i + width + 1]
        assert future[i] == (f.max() if f.size else 0.0)


def test_gain_is_exactly_one_outside_onsets_and_clamped_inside():
    kick, _ = kick_track(seconds=4)
    spec = SpectralBassSpec(**GAIN0)
    bass, h = generate_harmonics(kick, spec)
    src = bass.samples[:, 0]
    raw = h.samples[:, 0]
    gain, mask = transient_gain(src, raw, FS, 8192, 1.0)
    quiet = np.convolve(mask > 0, np.ones(int(0.004 * FS)), mode="same") == 0
    assert quiet.any() and np.all(gain[quiet] == 1.0)
    lo, hi = 10 ** (TR_GAIN_DB[0] / 20), 10 ** (TR_GAIN_DB[1] / 20)
    assert gain.min() >= lo * (1 - 1e-6) and gain.max() <= hi * (1 + 1e-6)
    assert gain.min() < 0.5 and gain.max() > 1.5        # it does cut pre-echo and lift attacks
    zero, _ = transient_gain(src, raw, FS, 8192, 0.0)
    assert np.allclose(zero, 1.0, atol=1e-12)


def test_strength_scales_the_exponent_with_the_mask(monkeypatch):
    # gain = g ** (strength * mask): half mask at full strength == full mask at half strength.
    kick, _ = kick_track(seconds=3)
    bass, h = generate_harmonics(kick, SpectralBassSpec(**GAIN0))
    src, raw = bass.samples[:, 0], h.samples[:, 0]
    monkeypatch.setattr(sb, "onset_mask", lambda source, fs, size, context=(): np.full(source.size, 0.5))
    a, _ = transient_gain(src, raw, FS, 8192, 1.0)
    monkeypatch.setattr(sb, "onset_mask", lambda source, fs, size, context=(): np.ones(source.size))
    b, _ = transient_gain(src, raw, FS, 8192, 0.5)
    full, _ = transient_gain(src, raw, FS, 8192, 1.0)
    assert np.allclose(a, b, rtol=1e-9) and not np.allclose(a, full, rtol=1e-3)


def test_transient_fraction_counts_only_the_real_input():
    # A hit near the end: its mask runs on into the alignment padding, which must not count.
    n = int(0.6 * FS)
    t = np.arange(n) / FS
    hit = np.where(t >= 0.45, 0.6 * np.sin(2 * np.pi * 50 * (t - 0.45)) * np.exp(-(t - 0.45) / 0.15), 0.0)
    spec = SpectralBassSpec(transient_restore=1.0)
    shift = path_offset_samples(spec.as_virtual_bass(), FS)
    assert shift > 0
    padded = AudioBuffer(np.concatenate([hit, np.zeros(shift)])[:, None], FS)
    m = onset_mask(generate_harmonics(padded, spec)[0].samples[:, 0], FS, spec.fft_size)
    rep = spectral_bass(AudioBuffer(hit[:, None], FS), spec)[1]
    assert rep.transient_fraction == round(np.count_nonzero(m[:n] > 0.01) / n, 4)
    assert rep.transient_fraction != round(np.count_nonzero(m > 0.01) / n, 4)


def kick_over_held_note(note_amp, seconds=8):
    kick, onsets = kick_track(seconds=seconds)
    t = np.arange(kick.frames) / FS
    return AudioBuffer((kick.samples[:, 0] + note_amp * np.sin(2 * np.pi * 45 * t))[:, None], FS), onsets


def rise_db(h, onsets, shift, after_ms=10):
    """Harmonic envelope after the hit vs the 50 ms before it (median over hits)."""
    e = envelope(advance(h, shift), ms=5.0)
    r = [20 * np.log10(e[i + int(after_ms * FS / 1000)]
                       / np.sqrt(np.mean(e[i - int(0.05 * FS): i - int(0.005 * FS)] ** 2)))
         for i in onsets[1:-1]]
    return float(np.median(r))


def test_wide_detector_finds_a_kick_over_a_held_note():
    x, onsets = kick_over_held_note(0.3)
    vb = VirtualBassSpec(**GAIN0)
    shift = path_offset_samples(vb, FS)
    nld = rise_db(nld_harmonics(x, vb)[1].samples[:, 0], onsets, shift)
    off = rise_db(harmonics(x, **GAIN0), onsets, shift)
    bass = rise_db(harmonics(x, transient_restore=1.0, onset_detector="bass", **GAIN0), onsets, shift)
    wide = rise_db(harmonics(x, transient_restore=1.0, onset_detector="wide", **GAIN0), onsets, shift)
    assert abs(bass - off) < 1 and wide > off + 2.5 and abs(wide - nld) < 2
    reports = {d: spectral_bass(x, SpectralBassSpec(transient_restore=1.0, onset_detector=d))[1] for d in ("bass", "wide")}
    assert reports["bass"].transient_fraction < 0.1 < 0.3 < reports["wide"].transient_fraction


def test_hi_hats_do_not_trigger_restoration():
    from scipy.signal import butter, sosfilt
    x = tones((35.0, 52.5), (0.3, 0.3), seconds=12)
    rng = np.random.default_rng(1)
    hat = np.zeros(x.frames)
    for k in np.arange(0.25, 11.9, 0.125):
        n0, n = int(k * FS), int(0.03 * FS)
        hat[n0: n0 + n] = 0.3 * rng.standard_normal(n) * np.exp(-np.arange(n) / (0.008 * FS))
    hat = sosfilt(butter(4, 1500, "highpass", fs=FS, output="sos"), hat)   # well above 4 x 80 Hz
    with_hats = AudioBuffer(x.samples + hat[:, None], FS)
    wide = SpectralBassSpec(transient_restore=1.0, onset_detector="wide")
    assert spectral_bass(with_hats, wide)[1].transient_fraction == spectral_bass(x, wide)[1].transient_fraction


def test_beat_guard_keeps_beating_off_the_harmonics():
    # Held notes under frequent hits: with "wide" the mask is on most of the time.
    x = tones((35.0, 52.5), (0.3, 0.3), seconds=12)
    body = np.zeros(x.frames)
    for k in np.arange(0.5, 11.9, 0.5):     # 140 Hz = 4 x 35: on the notes' harmonic series
        n0, tt = int(k * FS), np.arange(int(0.3 * FS)) / FS
        body[n0: n0 + tt.size] = 0.6 * np.sin(2 * np.pi * 140 * tt) * np.exp(-tt / 0.06) * np.clip(tt / 0.002, 0, 1)
    x = AudioBuffer(x.samples + body[:, None], FS)

    def imd(**kw):
        return off_series_db(harmonics(x, **GAIN0, **kw), (35.0, 52.5), FS, 11 * FS)

    off, default = imd(), imd(transient_restore=1.0)
    wide = imd(transient_restore=1.0, onset_detector="wide")
    guarded = imd(transient_restore=1.0, onset_detector="wide", beat_guard_ms=100)
    assert abs(default - off) < 0.1                  # "bass" does not fire on these hits
    assert wide > off + 10 and guarded < wide - 2


def test_beat_guard_never_holds_up_the_harmonics(monkeypatch):
    # The follower goes on the source envelope only: on a kick alone the tail
    # must decay as without it (putting it on the harmonics made the kick flat).
    kick, onsets = kick_track(seconds=6)
    shift = path_offset_samples(VirtualBassSpec(**GAIN0), FS)

    def tail_db(**kw):
        e = envelope(advance(harmonics(kick, transient_restore=1.0, **GAIN0, **kw), shift), ms=5.0)
        return float(np.median([20 * np.log10(e[i + int(0.2 * FS)] / e[i + int(0.05 * FS)]) for i in onsets[1:-1]]))

    assert tail_db(beat_guard_ms=100) == pytest.approx(tail_db(), abs=0.5)
    calls = []
    real = sb._follow
    monkeypatch.setattr(sb, "_follow", lambda e, fs, r: calls.append(r) or real(e, fs, r))
    harmonics(kick, transient_restore=1.0, beat_guard_ms=100, **GAIN0)
    assert calls == [100.0]                           # once per channel: the source only
    calls.clear()
    harmonics(kick, transient_restore=1.0, **GAIN0)
    assert calls == []


def test_defaults_restore_from_the_bass_band_only():
    spec = SpectralBassSpec()
    assert spec.onset_detector == "bass" and spec.beat_guard_ms == 0.0


@pytest.mark.parametrize("n", [1, 7, 5000])
def test_peak_follower_is_exact(n):
    e = np.random.default_rng(n).random(n)
    f = sb._follow(e, FS, 1.0)
    tau = FS * 1.0 / 1000
    for i in sorted({0, n // 2, n - 1}):
        m = np.arange(i + 1)
        assert f[i] == pytest.approx(np.max(e[: i + 1] * np.exp(-(i - m) / tau)), rel=1e-9)
    assert np.all(f >= e * (1 - 1e-12))


def faded_tone(freq, start_s, seconds=5, amp=0.3):
    t = np.arange(seconds * FS) / FS
    return amp * np.clip((t - start_s) / 0.005, 0, 1) * np.sin(2 * np.pi * freq * t)


def test_onsets_from_every_band_count():
    source, context = faded_tone(50, 1.0), faded_tone(200, 3.0)
    m = onset_mask(source, FS, 8192, (context,))
    assert m[int(1.02 * FS)] > 0.99 and m[int(3.02 * FS)] > 0.99
    assert m[int(2.0 * FS)] == 0          # between them: steady


def test_nearly_empty_band_cannot_make_onsets():
    # Clicks 130 dB below the bass: under the shared silence floor, so no onsets.
    source = faded_tone(50, 0.0)
    clicks = np.zeros_like(source)
    clicks[np.arange(int(1.0 * FS), source.size, int(0.5 * FS))] = 1e-7
    alone = onset_mask(source, FS, 8192)
    assert np.array_equal(onset_mask(source, FS, 8192, (clicks,)), alone)


def test_disabled_spec_bypasses_at_an_incompatible_rate():
    x = AudioBuffer(np.random.default_rng(0).standard_normal((8000, 1)) * 0.1, 8000)
    off = SpectralBassSpec(enabled=False, fft_size=2048, cutoff_hz=30)
    out, rep = spectral_bass(x, off)
    assert out is x and rep.bypassed
    assert all(np.all(b.samples == 0) for b in generate_harmonics(x, off))
    with pytest.raises(ValueError, match="bins"):
        spectral_bass(x, SpectralBassSpec(fft_size=2048, cutoff_hz=30))
    with pytest.raises(ValueError, match="bins"):
        generate_harmonics(AudioBuffer(np.zeros((0, 1)), 8000), SpectralBassSpec(fft_size=2048, cutoff_hz=30))
    empty = generate_harmonics(AudioBuffer(np.zeros((0, 2)), FS), SpectralBassSpec())
    assert all(b.frames == 0 and b.channels == 2 for b in empty)


def kick_left_note_both(note_amp=0.05, seconds=6):
    kick, onsets = kick_track(seconds=seconds)
    note = note_amp * np.sin(2 * np.pi * 45 * np.arange(kick.frames) / FS)
    return AudioBuffer(np.column_stack([kick.samples[:, 0] + note, note]), FS), onsets


def rise_on_hits(h, onsets):
    e = envelope(h, ms=5.0)
    return float(np.median([20 * np.log10(np.max(e[i: i + int(0.05 * FS)]) / np.median(e[i - int(0.3 * FS): i - int(0.2 * FS)]))
                            for i in onsets[1:-1]]))


def test_linked_transients_give_both_channels_the_same_gain():
    # Kick on the left only: linked, the right side follows the shared gain (image kept, like a
    # linked compressor); unlinked, the right side ignores the hit and the L/R balance moves.
    x, onsets = kick_left_note_both()
    linked = generate_harmonics(x, SpectralBassSpec(transient_restore=1.0, **GAIN0))[1].samples
    alone = generate_harmonics(x, SpectralBassSpec(transient_restore=1.0, link_transients=False, **GAIN0))[1].samples
    assert rise_on_hits(linked[:, 1], onsets) > rise_on_hits(alone[:, 1], onsets) + 4
    assert np.array_equal(linked[:, 0], alone[:, 0]) is False
    rep = spectral_bass(x, SpectralBassSpec(transient_restore=1.0))[1]
    assert rep.transient_fraction == pytest.approx(onset_mask(
        generate_harmonics(x, SpectralBassSpec())[0].samples, FS, 8192)[: x.frames].__gt__(0.01).mean(), abs=2e-3)


def test_linking_changes_nothing_for_centred_material():
    kick, _ = kick_track(seconds=4)
    centred = AudioBuffer(np.column_stack([kick.samples[:, 0]] * 2), FS)
    a = spectral_bass(centred, SpectralBassSpec(transient_restore=1.0))[0].samples
    b = spectral_bass(centred, SpectralBassSpec(transient_restore=1.0, link_transients=False))[0].samples
    assert np.array_equal(a, b)


def test_restoration_and_hybrid_share_one_onset_detector(monkeypatch):
    import backend.dsp.hybrid_bass as hb
    x = np.zeros(FS)
    x[FS // 2:] = 0.3 * np.sin(2 * np.pi * 50 * np.arange(FS // 2) / FS)
    assert onset_mask(x, FS, 8192).max() > 0.99 and hb.attack_weight(x, FS, 60.0, 30.0).max() > 0.99
    monkeypatch.setattr(sb, "onset_strength", lambda envelopes, fs: np.zeros_like(envelopes[0]))
    monkeypatch.setattr(hb, "onset_strength", sb.onset_strength)
    assert onset_mask(x, FS, 8192).max() == 0 and hb.attack_weight(x, FS, 60.0, 30.0).max() == 0


def test_onset_bands_handle_short_input():
    assert onset_bands(np.ones(1), FS, 80.0) == ()
    bands = onset_bands(np.ones(5), FS, 80.0)
    assert len(bands) == 2 and all(b.shape == (5,) and np.all(np.isfinite(b)) for b in bands)


def test_restoration_report_and_channels():
    kick, _ = kick_track(seconds=4)
    off = spectral_bass(kick, SpectralBassSpec())[1]
    on = spectral_bass(kick, SpectralBassSpec(transient_restore=1.0))[1]
    assert off.transient_fraction is None and 0.2 < on.transient_fraction < 0.8
    silent = AudioBuffer(np.zeros((FS, 1)), FS)
    assert spectral_bass(silent, SpectralBassSpec(transient_restore=1.0))[1].transient_fraction == 0.0
    stereo = AudioBuffer(np.column_stack([kick.samples[:, 0], np.zeros(kick.frames)]), FS)
    h = generate_harmonics(stereo, SpectralBassSpec(transient_restore=1.0))[1].samples
    assert np.max(np.abs(h[:, 0])) > 0.01 and np.all(h[:, 1] == 0)
    for n in (1, 100, 5000):
        out, rep = spectral_bass(AudioBuffer(np.full((n, 1), 0.1), FS), SpectralBassSpec(transient_restore=0.7))
        assert out.frames == n and np.all(np.isfinite(out.samples)) and rep.transient_fraction is not None


# --- stereo and mono ---------------------------------------------------------------------------------

def test_identical_channels_stay_identical_and_match_mono():
    mono = pink_noise(seconds=2).samples[:, 0]
    out_st, _ = spectral_bass(AudioBuffer(np.column_stack([mono, mono]), FS), SpectralBassSpec())
    out_mono, _ = spectral_bass(AudioBuffer(mono, FS), SpectralBassSpec())
    np.testing.assert_array_equal(out_st.samples[:, 0], out_st.samples[:, 1])
    np.testing.assert_allclose(out_st.samples[:, 0], out_mono.samples[:, 0], atol=1e-15)


def test_left_channel_never_leaks_into_right():
    left = pink_noise(seconds=2).samples[:, 0]
    out, _ = spectral_bass(AudioBuffer(np.column_stack([left, np.zeros_like(left)]), FS), SpectralBassSpec())
    assert np.all(out.samples[:, 1] == 0.0)


# --- timing ----------------------------------------------------------------------------------------------

def test_output_is_dry_plus_advanced_harmonics_with_and_without_boost():
    x = pink_noise(seconds=2, channels=2)
    for boost in (None, FilterChain([FilterSpec("low_shelf", 150, gain_db=4)])):
        spec = SpectralBassSpec()
        out, report = spectral_bass(x, spec, boost)
        shift = report.path_offset_samples
        assert shift == path_offset_samples(spec.as_virtual_bass(), FS, boost)
        dry = FilterChain([FilterSpec("highpass", 80, order=4, alignment="linkwitz_riley")]).apply(x)
        if boost is not None:
            dry = boost.apply(dry)
        padded = AudioBuffer(np.vstack([x.samples, np.zeros((shift, 2))]), FS)
        harm = generate_harmonics(padded, spec)[1].samples[shift: shift + x.frames]
        np.testing.assert_allclose(out.samples, dry.samples + harm, atol=1e-12)
        assert out.frames == x.frames and report.added_latency_samples == 0


# --- edge cases, performance, report, validation -----------------------------------------------------------

def test_silence_bypass_and_short_buffers():
    out, report = spectral_bass(AudioBuffer(np.zeros((FS, 2)), FS), SpectralBassSpec())
    assert np.all(out.samples == 0) and report.harmonics_rms_dbfs is None
    x = sine(48, seconds=0.5)
    out, report = spectral_bass(x, SpectralBassSpec(enabled=False))
    assert out is x and report.bypassed
    bass, harm = generate_harmonics(x, SpectralBassSpec(enabled=False))
    assert np.all(bass.samples == 0) and np.all(harm.samples == 0)
    for n in (0, 1, 15, 8191, 8193):
        out, _ = spectral_bass(AudioBuffer(np.random.default_rng(n).standard_normal((n, 2)) * 0.3, FS), SpectralBassSpec())
        assert out.frames == n and np.all(np.isfinite(out.samples))


def test_statistics_exclude_the_padding():
    _, report = spectral_bass(sine(47.3, seconds=4), SpectralBassSpec())
    assert report.active_fraction > 0.95
    assert report.mean_peaks_per_frame == pytest.approx(1.0, abs=0.1)


def test_speed_and_memory_are_reasonable():
    x = pink_noise(seconds=10, channels=2)
    tracemalloc.start()
    start = time.perf_counter()
    spectral_bass(x, SpectralBassSpec())
    elapsed = time.perf_counter() - start
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert elapsed < 15          # measured ~2 s for 10 s of stereo audio
    assert peak < 200 * 2 ** 20  # bytes


def test_report_is_json_ready():
    out, report = spectral_bass(sine(48), SpectralBassSpec(harmonics_gain_db=3))
    assert isinstance(report, SpectralBassReport) and report.output_frames == out.frames
    data = report.to_dict()
    assert json.loads(json.dumps(data, allow_nan=False)) == data


def test_presets_keep_auto_values_and_roundtrip():
    spec = SpectralBassSpec(fft_size=16384, peak_threshold_db=-24)
    data = spec.to_dict()
    assert data["upper_hz"] is None and data["alignment_f0_hz"] is None
    assert SpectralBassSpec.from_dict(json.loads(json.dumps(data))) == spec


@pytest.mark.parametrize("field, value", [
    ("fft_size", 1000), ("fft_size", 8192.0), ("fft_size", True), ("peak_threshold_db", -61),
    ("peak_threshold_db", -3), ("cutoff_hz", 20), ("nld", "tanh"), ("enabled", 1),
    ("transient_restore", -0.1), ("transient_restore", 1.5), ("transient_restore", True),
    ("transient_restore", "1"), ("transient_restore", float("nan")),
    ("onset_detector", "full"), ("onset_detector", None), ("onset_detector", 1),
    ("beat_guard_ms", -1), ("beat_guard_ms", 301), ("beat_guard_ms", True), ("beat_guard_ms", "100"),
    ("link_transients", 1), ("link_transients", "yes"),
])
def test_spec_rejects_bad_values(field, value):
    with pytest.raises(ValueError):
        SpectralBassSpec(**{field: value})


def test_resolution_is_checked_inside_the_band():
    spec = SpectralBassSpec(fft_size=2048, cutoff_hz=40, bass_min_hz=20)
    with pytest.raises(ValueError, match="bins between 20.0 and 40.0 Hz"):
        spectral_bass(AudioBuffer(np.zeros(100), 96000), spec)
    assert set(FFT_SIZES) == {2048, 4096, 8192, 16384, 32768}


@pytest.mark.parametrize("data, message", [([1], "JSON object"), ({"hop": 512}, "unknown spectral bass keys")])
def test_from_dict_explains_what_is_wrong(data, message):
    with pytest.raises(ValueError, match=message):
        SpectralBassSpec.from_dict(data)


def test_rejects_wrong_argument_types():
    with pytest.raises(ValueError, match="AudioBuffer"):
        spectral_bass(np.zeros(10), SpectralBassSpec())
    with pytest.raises(ValueError, match="SpectralBassSpec"):
        spectral_bass(sine(50, seconds=0.1), VirtualBassSpec())
    with pytest.raises(ValueError, match="FilterChain"):
        spectral_bass(sine(50, seconds=0.1), SpectralBassSpec(), boost=["shelf"])


# --- phase: waveform, reference and the previous-frame check ------------------------------------

@pytest.mark.parametrize("nld", ["full_wave", "arctan", "mixed"])
def test_waveform_matches_the_nld_not_only_the_spectrum(nld):
    # Same magnitudes are not enough: the harmonics' phases set the waveform
    # (crest factor, attack shape). A wrong phase reference or lost phase lock
    # leaves the magnitudes intact and changes this.
    x = sine(47.3, seconds=4)
    a = harmonics(x, nld=nld)[FS:-FS]
    b = nld_harmonics(x, VirtualBassSpec(nld=nld))[1].samples[FS:-FS, 0]
    assert np.corrcoef(a, b)[0, 1] > 0.999
    assert 20 * np.log10(np.std(a - b) / np.std(b)) < -25   # measured about -33 dB


def test_band_resolution_counts_from_bass_min():
    # 30..40 Hz at 8192 / 48 kHz is 1.7 bins: refused, although 0..40 Hz would be 6.8.
    with pytest.raises(ValueError, match="1.7 bins between 30.0 and 40.0 Hz"):
        spectral_bass(sine(35, seconds=0.2), SpectralBassSpec(cutoff_hz=40, bass_min_hz=30))


def _frame(x, start, size=8192):
    from backend.dsp.spectral_bass import _window
    seg = np.roll(x[start: start + size] * _window(size), -size // 2)
    spectrum = np.fft.rfft(seg)
    return np.abs(spectrum), np.angle(spectrum)


def test_previous_phase_is_used_only_when_reliable():
    from backend.dsp.spectral_bass import _bin_offset
    size, hop = 8192, 2048
    t = np.arange(FS * 2) / FS
    x = 0.4 * np.sin(2 * np.pi * 47.3 * t)
    mag0, ph0 = _frame(x, 10000)
    mag1, ph1 = _frame(x, 10000 + hop)
    k = int(np.argmax(mag1[1:20])) + 1
    true_delta = 47.3 / (FS / size) - k
    # Reliable previous frame: phase vocoder, exact.
    delta, used_pv = _bin_offset(k, mag1, ph1, (mag0, ph0, np.array([k])), hop, size)
    assert used_pv and delta == pytest.approx(true_delta, abs=1e-6)
    # Previous frame had no peak near k (e.g. silence before an onset): parabolic instead.
    for prev_peaks in (np.array([], dtype=int), np.array([k + 3])):
        delta, used_pv = _bin_offset(k, mag1, ph1, (mag0, ph0, prev_peaks), hop, size)
        assert not used_pv and delta == pytest.approx(true_delta, abs=0.05)
    # Previous peak more than 20 dB weaker: not trusted either.
    delta, used_pv = _bin_offset(k, mag1, ph1, (mag0 * 0.05, ph0, np.array([k])), hop, size)
    assert not used_pv
    # No previous frame at all.
    assert _bin_offset(k, mag1, ph1, None, hop, size)[1] is False


def test_dry_bass_option_is_shared_with_virtual_bass():
    from backend.dsp.virtual_bass import dry_path
    x = pink_noise(seconds=2)
    spec = SpectralBassSpec(dry_bass_db=-6.0)
    out, report = spectral_bass(x, spec)
    shift = report.path_offset_samples
    padded = AudioBuffer(np.vstack([x.samples, np.zeros((shift, 1))]), FS)
    harm = generate_harmonics(padded, spec)[1].samples[shift: shift + x.frames]
    np.testing.assert_allclose(out.samples, dry_path(x, spec.as_virtual_bass()).samples + harm, atol=1e-12)
    with pytest.raises(ValueError, match="dry_bass_db"):
        SpectralBassSpec(dry_bass_db=-6.0, highpass_dry=False)