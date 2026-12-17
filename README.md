# boomSound

Perceptual bass design workbench: DSP design, bass enhancement and level-matched A/B listening for small speakers.

## Setup

```bash
pip install -r requirements.txt
python -m pytest  # 789 tests, 100% coverage
```

## Modules

| Module | What it does |
|---|---|
| `backend/dsp/audio_engine.py` | `AudioBuffer`, WAV load/save, gain, mono/stereo, resampling, `conform()` to bring candidates to one format |
| `backend/dsp/levels.py` | dBFS, true-peak estimate (4x oversampling), BS.1770-4 integrated loudness, verified normalisation and A/B level matching with `MatchReport`, JSON headroom report |
| `backend/dsp/filters.py` | `FilterSpec` / `FilterChain`: peaking, shelves, Butterworth / Linkwitz-Riley / resonant-Q high and low pass, two-way crossover, response tables, stability check, JSON presets, biquad export |
| `backend/dsp/virtual_bass.py` | Virtual bass: LR4 split at the speaker cutoff, high-pass at `bass_min_hz` before the NLD, NLDs `full_wave` (even), `arctan` (odd, fundamental removed) and `mixed` (power-preserving `harmonic_balance`), envelope-normalised harmonics with soft activity floor, optional 2-8x oversampling (default 2x), alignment at the NLD's characteristic harmonic, `compensated` (time-aligned, same length) or `causal` latency, optional stereo link, `VirtualBassReport` with fundamental residual |
| `backend/dsp/spectral_bass.py` | Spectral virtual bass: STFT peaks, phase-vocoder frequency, per-component phase-locked harmonics with the NLD's timbre; removes intermodulation between separable notes (~14 Hz apart at 8192); smears transients unless `transient_restore` (onset-gated attack transfer: kick attack 33 ms → 2 ms, held notes untouched; options `onset_detector="wide"` and `beat_guard_ms` for kicks over a held bass note) |
| `backend/dsp/hybrid_bass.py` | Hybrid: NLD harmonics for ~60 ms on each attack, spectral (with transient restoration) everywhere else; weight 1 / 0 reproduce `virtual_bass` / `spectral_bass` exactly |
| `backend/dsp/loudness_compensation.py` | Deep bass at low volume: ISO 226:2003 equal-loudness compensation for a playback volume, as a 2-shelf EQ above the speaker cutoff (fit error < 0.6 dB, never louder than full volume) plus extra virtual-bass harmonics for the part below it |
| `backend/dsp/pipeline.py` | The chosen chain behind one entry point: `BoomSoundSpec` (JSON), `process(audio, spec, volume_db)`, `stems()` (dry + harmonics apart, adding up exactly to `process`), `compensation_table()` (per-volume gain, Web Audio low shelves, harmonics gain) and `mix_stems()` (the live player's reference, equal to `process` within 1e-9) |

## Quick example

```python
from backend.dsp.audio_engine import conform, load_audio, save_audio
from backend.dsp.filters import FilterChain, FilterSpec
from backend.dsp.levels import level_report, match_levels

song = conform(load_audio("track.wav"), 48000, 2)

eq = FilterChain([
    FilterSpec("highpass", 30, order=4),                # protect the woofer
    FilterSpec("low_shelf", 80, gain_db=6),             # bass boost
    FilterSpec("peaking", 160, q=2, gain_db=-3),        # tame a box resonance
], name="home-sub")

print(eq.max_gain_db(48000))         # headroom to reserve
boosted = eq.apply(song)

(a, b), match = match_levels([song, boosted], method="lufs")
print(match.to_dict())  # how the match was obtained, for the experiment log
print(level_report(b))
save_audio(b, "out/boosted.wav")
open("presets/home-sub.json", "w").write(eq.to_json())
```

## Design choices worth stating in the report

- **Specs, not coefficients.** Presets store frequency, Q and gain; coefficients are computed for the actual sample rate, so a preset works at 44.1, 48 or 96 kHz.
- **Untrusted input is rejected early.** `FilterSpec` accepts only real numbers (no `True`, strings or NaN), keeps frequency at 1 Hz or above, gain within ±48 dB and Q within 0.05–50, and normalises NumPy types so presets always serialise. `FilterChain.from_json` turns every malformed preset into a `ValueError` naming the faulty filter. Bounds live in `MIN_FREQ_HZ`, `MAX_GAIN_DB`, `MIN_Q`, `MAX_Q`.
- **Every designed filter is verified before use.** `design()` rejects non-finite coefficients and unstable sections using the exact biquad stability triangle (`|a2| < 1`, `|a1| < 1 + a2`) rather than `np.roots`, which is least accurate exactly where it matters, near the unit circle. Below 1 Hz an 8th-order high-pass can turn unstable from float64 rounding alone.
- **SOS everywhere.** Second-order sections avoid the numerical problems of high-order direct-form filters at low frequencies.
- **PCM export refuses overs** instead of clipping silently. Candidates can be saved as `FLOAT` and level-matched later.
- **Loudness needs at least 32 kHz.** Below that the K-weighting shelf (1.68 kHz) deviates from the standard by up to 0.7 dB and turns unstable under ~4 kHz, so `integrated_loudness` refuses and asks for `conform()` instead of returning a wrong number.
- **Fair A/B by construction, verified on the output.** `match_levels` refuses candidates with different sample rate, channel count or length, re-measures every matched candidate and raises `LevelMatchError` if any misses the common level. This is not paranoia: LUFS does not scale exactly with gain, because blocks near -70 LUFS can cross the absolute gate (a -64 LUFS signal normalized to -23 lands at -25.3). It returns a `MatchReport` with input levels, gains, common attenuation, achieved levels and final true peaks, for the experiment log.
- **True peak is an estimate.** 4x oversampling with SciPy's interpolator, never below the sample peak; not a certified BS.1770 meter until checked against reference signals.
- **Headroom vs ceiling.** `level_report` gives both the margin to 0 dBTP (`headroom_db`) and to the operating ceiling (`ceiling_margin_db`, default -1 dBTP).
- **Level-matching method is a declared choice.** K-weighting de-emphasises bass, so LUFS and RMS matching give a bass boost different handicaps. Measured on pink noise with a 100 Hz low shelf: +9 dB of boost raises RMS by 6.4 dB but LUFS by only 1.3 dB, so under RMS matching the boosted candidate plays 5.2 dB quieter than under LUFS matching (+6 dB: 3.3 dB; +12 dB: 7.0 dB). A treble boost does the opposite (`test_rms_matching_penalises_a_bass_boost_more_than_lufs`, `test_the_opposite_happens_for_a_presence_boost`).
- **Crossover sums are electrical.** Acoustic summation needs measured complex driver responses and time alignment.
- **Biquad export** supports the standard sign convention (SciPy, CamillaDSP) and miniDSP's inverted `a1`/`a2`. Check the target before use.
- **Virtual bass oversampling: 2x by default, on measurement.** Aliasing must be measured with fundamentals that do not divide the sample rate, or aliases land on harmonics and hide (an earlier note here claimed < -100 dB without oversampling: that measurement had this flaw). |x| aliases, -12 dB per doubling: worst case at 1x (cutoff 250 Hz, f0 212 Hz) -74.6 dB, at 2x -86.6 dB. arctan does not alias measurably.
- **Virtual bass level tracks the bass.** The NLD runs on the envelope-normalised signal, so harmonics follow the bass linearly over 60 dB; arctan would otherwise give quiet bass almost no harmonics.
- **Cutoff is a parameter.** The speaker is not chosen yet.
- **No dither** on PCM_16 export yet.

## Experiments

See `experiments/README.md`: deterministic scripts that reproduce every figure in the module docs, and `render_candidates.py` for LUFS-matched listening sets.