"""Test signals and spectral measurements shared by the bass test files."""
import numpy as np

from backend.dsp.audio_engine import AudioBuffer

FS = 48000


def sine(freq, amp=0.5, seconds=2.0, fs=FS, channels=1, phase=0.0):
    t = np.arange(int(fs * seconds)) / fs
    x = amp * np.sin(2 * np.pi * freq * t + phase)
    return AudioBuffer(np.tile(x[:, None], (1, channels)), fs)


def tones(freqs, amps, seconds=2.0, fs=FS):
    t = np.arange(int(fs * seconds)) / fs
    return AudioBuffer(sum(a * np.sin(2 * np.pi * f * t) for f, a in zip(freqs, amps)), fs)


def pink_noise(seconds=3, fs=FS, rms=0.1, seed=11, channels=1):
    rng = np.random.default_rng(seed)
    cols = []
    for _ in range(channels):
        white = rng.standard_normal(int(fs * seconds))
        freqs = np.fft.rfftfreq(white.size, 1 / fs)
        spectrum = np.fft.rfft(white)
        spectrum[1:] /= np.sqrt(freqs[1:])
        spectrum[0] = 0.0
        pink = np.fft.irfft(spectrum, n=white.size)
        cols.append(rms * pink / np.sqrt(np.mean(pink ** 2)))
    return AudioBuffer(np.column_stack(cols), fs)


def kick_track(seconds=4.0, period=0.75, first=0.5, fs=FS):
    """Synthetic kick: pitch sweep 120 -> 50 Hz in 30 ms, 150 ms decay. Returns (buffer, onsets)."""
    x = np.zeros(int(fs * seconds))
    t = np.arange(int(0.6 * fs)) / fs
    hit = 0.8 * np.sin(2 * np.pi * np.cumsum(50 + 70 * np.exp(-t / 0.03)) / fs) * np.exp(-t / 0.15)
    onsets, s = [], first
    while s + 0.6 < seconds:
        i = int(s * fs)
        x[i:i + hit.size] += hit
        onsets.append(i)
        s += period
    return AudioBuffer(x, fs), onsets


def level_at(x, freq, fs=FS, skip=0.5):
    """Windowed (Blackman) spectral magnitude at freq, after `skip` seconds of transients."""
    x = np.asarray(x)[int(skip * fs):]
    spectrum = np.abs(np.fft.rfft(x * np.blackman(x.size)))
    freqs = np.fft.rfftfreq(x.size, 1 / fs)
    return spectrum[np.argmin(np.abs(freqs - freq))]


def rel_db(a, b):
    return 20 * np.log10(max(a, 1e-300) / b)


def off_series_db(y, fundamentals, start, stop, fs=FS, tol=0.05):
    """Share (dB) of energy in y[start:stop] off the harmonic series of the fundamentals.

    The window must hold a whole number of cycles of every fundamental (e.g.
    10 s with frequencies on a 0.1 Hz grid) and stay clear of both signal ends.
    """
    seg = np.asarray(y)[start:stop]
    power = np.abs(np.fft.rfft(seg)) ** 2
    freqs = np.fft.rfftfreq(seg.size, 1 / fs)
    on = np.zeros(freqs.size, bool)
    for f0 in fundamentals:
        for m in range(1, int(fs / 2 / f0) + 1):
            on |= np.abs(freqs - m * f0) < tol
    return 10 * np.log10(max(power[~on].sum(), 1e-300) / power.sum())


def strongest_in_band(y, lo, hi, fs=FS, skip=0.5):
    x = np.asarray(y)[int(skip * fs):]
    spectrum = np.abs(np.fft.rfft(x * np.blackman(x.size)))
    freqs = np.fft.rfftfreq(x.size, 1 / fs)
    band = (freqs >= lo) & (freqs <= hi)
    return freqs[band][np.argmax(spectrum[band])]


def advance(samples, shift):
    """Shift earlier by `shift` samples, zero-filling the end (same length)."""
    return np.concatenate([samples[shift:], np.zeros((shift,) + samples.shape[1:])])


def envelope(y, fs=FS, ms=2.0):
    w = int(fs * ms / 1000)
    return np.sqrt(np.convolve(np.asarray(y) ** 2, np.ones(w) / w, mode="same"))