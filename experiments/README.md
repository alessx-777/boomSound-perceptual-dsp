# Experiments

Deterministic scripts that reproduce every figure quoted in the module docs.
Run from the repository root; CSV files go to `experiments/out/` unless `--out` says otherwise.

| Script | Reproduces | Runtime |
|---|---|---|
| `python -m experiments.aliasing_study` | NLD aliasing vs oversampling (`aliasing.csv`) | ~1 min |
| `python -m experiments.imd_study` | two-tone intermodulation, all methods; separability vs spacing | ~10 min |
| `python -m experiments.kick_transient` | attack, peak time and pre-echo on a synthetic kick, spectral with and without `transient_restore` | seconds |
| `python -m experiments.render_candidates song.wav --out listening/song [--blind]` | LUFS-matched WAVs for listening | seconds per minute of audio |
| `python -m experiments.render_loudness song.wav --out listening/loud [--volumes=-10,-20,-30]` | the excerpt at lower volumes: without compensation, with the EQ, with EQ + harmonics, and the full-volume reference; one common gain, NOT level-matched | seconds per volume |
| `python -m experiments.kick_body [--out folder]` | energy of a kick's body (80-150 Hz) through each candidate, LUFS-matched as in the listening tests: attack 0-20 ms, body 20-100, decay 100-200, attack/body, tail (decay vs body) and contrast (body vs the band before the hit); kick alone and over a held 45 Hz note | about a minute |

## Measurement rules learnt the hard way

- **Aliasing:** use fundamentals that do not divide the sample rate (47.3 Hz, not 48 Hz), or aliases land on harmonics and hide.
- **Off-series energy:** analyse a window of whole cycles (frequencies on a 0.1 Hz grid, 10 s), clear of both signal ends. Analysing up to the end put a false -33 dB floor under the spectral variant, which fades its harmonics over the last FFT window.

## Listening

`render_candidates` applies the same speaker simulation (4th-order high-pass at the cutoff) to every candidate except `riferimento__senza-taglio`, then level-matches all of them (LUFS by default, ceiling -1 dBTP). Listening without the speaker simulation, in headphones, would let the fundamental through and measure nothing. Default `--methods` are `nld,spectral_8192,spectral_8192_tr` (punch reference, spectral without and with transient restoration); `spectral_16384`, `spectral_16384_tr`, `spectral_8192_trw` (wide onset detection) and `spectral_8192_trwg` (wide + beat guard), `hybrid_8192` and `hybrid_8192_w` (NLD on attacks, spectral elsewhere) are also available. A `--dry` list that starts with a negative number needs `=`: `--dry=-6,keep`. With `--blind`, candidates become `A.wav`, `B.wav`, ...; the key is in `blind_key.json`.

`render_loudness` is listened to at a fixed headphone volume: set it on `riferimento__volume-pieno` (loud but comfortable, as when mixing), then play the others without touching it. The compensated files should keep the reference's bass balance; `senza-compensazione` should sound thin.

Both render scripts take `--cutoff` (virtual bass crossover) and `--speaker` (simulated speaker cutoff, default the same), refuse an `--out` folder that already holds an earlier render's WAV/JSON files (add `--overwrite` to delete just those), and `render_candidates` has the `eq` method: a conventional low-shelf boost (`--eq-gain`, default +6 dB at 2x the speaker cutoff) with no harmonics, the benchmark the virtual bass has to beat.

Method modifiers in `render_candidates` (any method but `eq`): `+pkN` peaking EQ of N dB at 110 Hz on the dry path, `+shN` the benchmark's low shelf on the dry path, `+gN` harmonics gain N dB; e.g. `--methods hybrid_8192,hybrid_8192+pk3,hybrid_8192+pk6,hybrid_8192+g-9`.