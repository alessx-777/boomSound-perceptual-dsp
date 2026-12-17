import dataclasses
import json

import numpy as np
import pytest

from backend.dsp.audio_engine import AudioBuffer
from backend.dsp.hybrid_bass import HybridBassSpec, hybrid_bass, hybrid_parts
from backend.dsp.loudness_compensation import LoudnessSpec, apply, plan, with_harmonics
from backend.dsp.pipeline import (
    DEFAULT_VOLUMES, BoomSoundSpec, PipelineReport, Stems, body_eq, compensation_table, mix_stems, process, stems,
)
from backend.dsp.spectral_bass import SpectralBassSpec
from signal_helpers import FS, kick_track, pink_noise


@pytest.fixture(scope="module")
def kick():
    return kick_track(seconds=3)[0]


@pytest.fixture(scope="module")
def stereo():
    k, _ = kick_track(seconds=3)
    note = 0.1 * np.sin(2 * np.pi * 45 * np.arange(k.frames) / FS)
    return AudioBuffer(np.column_stack([k.samples[:, 0] + note, 0.7 * k.samples[:, 0] + note]), FS)


# --- the preset ------------------------------------------------------------------------------------

def test_defaults_are_the_listening_tests_choices():
    spec = BoomSoundSpec()
    s = spec.bass.spectral
    assert isinstance(spec.bass, HybridBassSpec)
    assert s.transient_restore == 1.0 and s.onset_detector == "bass" and s.link_transients
    assert s.highpass_dry is False and s.harmonics_gain_db == -6.0 and s.fft_size == 8192
    assert (spec.body_peak_db, spec.body_peak_hz, spec.body_peak_q) == (4.0, 110.0, 1.0)
    assert spec.loudness == LoudnessSpec()


def test_body_eq_is_one_peaking_filter_or_none():
    chain = body_eq(BoomSoundSpec())
    assert [(f.kind, f.freq, f.gain_db, f.q) for f in chain.filters] == [("peaking", 110.0, 4.0, 1.0)]
    assert body_eq(BoomSoundSpec(body_peak_db=0)) is None


def test_spec_roundtrips_through_json():
    spec = BoomSoundSpec(bass=HybridBassSpec(spectral=SpectralBassSpec(cutoff_hz=70, transient_restore=1.0),
                                             attack_ms=80),
                         body_peak_db=3, body_peak_hz=120, loudness=LoudnessSpec(harmonics_tracking=0.7))
    data = json.loads(json.dumps(spec.to_dict(), allow_nan=False))
    assert BoomSoundSpec.from_dict(data) == spec
    assert BoomSoundSpec.from_dict({}) == BoomSoundSpec()


@pytest.mark.parametrize("field, value", [
    ("body_peak_db", -1), ("body_peak_db", 13), ("body_peak_hz", 50), ("body_peak_hz", 300),
    ("body_peak_q", 0.1), ("body_peak_q", True), ("bass", SpectralBassSpec()), ("loudness", {}),
])
def test_spec_rejects_bad_values(field, value):
    with pytest.raises(ValueError, match=field):
        BoomSoundSpec(**{field: value})


@pytest.mark.parametrize("data, message", [
    ([], "JSON object"), ({"peak": 3}, "unknown boomSound"), ({"bass": {"x": 1}}, "unknown hybrid"),
    ({"loudness": {"ref": 80}}, "unknown loudness"),
])
def test_from_dict_explains_what_is_wrong(data, message):
    with pytest.raises(ValueError, match=message):
        BoomSoundSpec.from_dict(data)


# --- process ----------------------------------------------------------------------------------------

def test_full_volume_is_the_hybrid_with_the_body_peak(kick):
    spec = BoomSoundSpec()
    out, rep = process(kick)
    ref, _ = hybrid_bass(kick, spec.bass, body_eq(spec))
    assert np.array_equal(out.samples, ref.samples) and out.frames == kick.frames
    assert rep.volume_db == 0 and rep.compensation["eq"]["filters"] == []


@pytest.mark.parametrize("volume", [-10.0, -30.0])
def test_lower_volume_adds_the_compensation(kick, volume):
    spec = BoomSoundSpec()
    out, rep = process(kick, spec, volume)
    comp = plan(spec.loudness, volume, FS)
    ref = apply(hybrid_bass(kick, with_harmonics(spec.bass, comp), body_eq(spec))[0], comp)
    assert np.array_equal(out.samples, ref.samples)
    assert rep.listening_phon == 80 + volume and rep.compensation["harmonics_extra_db"] == comp.harmonics_extra_db
    assert rep.bass["spec"]["spectral"]["harmonics_gain_db"] == pytest.approx(-6 + comp.harmonics_extra_db)


def test_body_peak_lifts_110_hz_on_the_dry_path_only():
    noise = pink_noise(seconds=4)
    with_peak, without = stems(noise, BoomSoundSpec()), stems(noise, BoomSoundSpec(body_peak_db=0))

    def band(x, lo, hi):
        spec = np.abs(np.fft.rfft(x)) ** 2
        f = np.fft.rfftfreq(x.size, 1 / FS)
        return 10 * np.log10(np.sum(spec[(f >= lo) & (f < hi)]))

    lift = band(with_peak.dry.samples[:, 0], 105, 115) - band(without.dry.samples[:, 0], 105, 115)
    assert lift == pytest.approx(4.0, abs=0.2)
    assert band(with_peak.dry.samples[:, 0], 900, 1100) - band(without.dry.samples[:, 0], 900, 1100) == pytest.approx(0, abs=0.1)
    # the harmonics keep their level; they move only by the peak's group delay, so they stay aligned with the dry path
    assert with_peak.report.harmonics_rms_dbfs == pytest.approx(without.report.harmonics_rms_dbfs, abs=0.01)
    assert with_peak.report.path_offset_samples != without.report.path_offset_samples


def test_report_is_json_ready_and_warns(kick):
    _, rep = process(kick, volume_db=-20)
    assert isinstance(rep, PipelineReport) and rep.warnings == ()
    json.dumps(rep.to_dict(), allow_nan=False)
    loud = AudioBuffer(np.clip(kick.samples * 4, -1, 1), FS)
    assert any("dBTP" in w for w in process(loud)[1].warnings)
    _, very_low = process(kick, volume_db=-70)
    assert any("phon" in w for w in very_low.warnings) and any("off its target" in w for w in very_low.warnings)
    silent, rep = process(AudioBuffer(np.zeros((FS, 2)), FS), volume_db=-10)
    assert np.all(silent.samples == 0) and rep.output_peak_dbfs is None and rep.output_true_peak_dbtp is None
    json.dumps(rep.to_dict(), allow_nan=False)


def test_process_checks_its_inputs(kick):
    with pytest.raises(ValueError, match="AudioBuffer"):
        process(kick.samples)
    with pytest.raises(ValueError, match="BoomSoundSpec"):
        process(kick, HybridBassSpec())
    with pytest.raises(ValueError, match="volume_db"):
        process(kick, volume_db=3)


# --- stems and the live mix ----------------------------------------------------------------------------

def test_stems_add_up_to_the_processed_signal(kick, stereo):
    for x in (kick, stereo):
        parts = stems(x)
        assert isinstance(parts, Stems)
        assert np.array_equal(parts.dry.samples + parts.harmonics.samples, process(x)[0].samples)


def test_disabled_bass_gives_the_input_as_dry_and_no_harmonics(kick):
    off = BoomSoundSpec(bass=HybridBassSpec(spectral=SpectralBassSpec(enabled=False)))
    parts = stems(kick, off)
    assert parts.dry is kick and np.all(parts.harmonics.samples == 0) and parts.report.bypassed
    assert np.array_equal(process(kick, off)[0].samples, kick.samples)


def test_harmonics_scale_linearly_with_their_gain(stereo):
    # The live player relies on this: extra harmonics = a gain on the harmonics stem.
    base = HybridBassSpec(spectral=SpectralBassSpec(transient_restore=1.0, highpass_dry=False))
    louder = dataclasses.replace(base, spectral=dataclasses.replace(base.spectral, harmonics_gain_db=-2.0))
    a = hybrid_parts(stereo, base)[1].samples
    b = hybrid_parts(stereo, louder)[1].samples
    assert np.max(np.abs(b - a * 10 ** (4 / 20))) < 1e-9 * np.max(np.abs(b))


@pytest.mark.parametrize("volume", [0.0, -10.0, -25.0, -45.0])
def test_live_mix_matches_offline_processing(stereo, volume):
    parts = stems(stereo)
    row = next(r for r in compensation_table()["rows"] if r["volume_db"] == volume)
    offline = process(stereo, volume_db=volume)[0].samples
    live = mix_stems(parts, row).samples
    assert np.max(np.abs(live - offline)) < 1e-9 * np.max(np.abs(offline))


def test_mix_stems_checks_its_inputs(kick):
    parts = stems(kick)
    with pytest.raises(ValueError, match="Stems"):
        mix_stems("stems", compensation_table()["rows"][0])
    for bad in ({}, {"gain": 1, "harmonics_gain": 1, "shelves": [{"frequency": 100}]}, {"gain": "x"}):
        with pytest.raises(ValueError, match="compensation_table row"):
            mix_stems(parts, bad)


# --- the table --------------------------------------------------------------------------------------------

def test_table_covers_0_to_minus_60_db_for_web_audio():
    table = compensation_table()
    rows = table["rows"]
    assert [r["volume_db"] for r in rows] == list(DEFAULT_VOLUMES) and len(rows) == 61
    assert rows[0]["gain"] == 1 and rows[0]["harmonics_gain"] == 1 and rows[0]["shelves"] == []
    for r in rows[1:]:
        assert len(r["shelves"]) == 2 and r["gain"] == pytest.approx(10 ** (r["volume_db"] / 20))
        assert all(s["type"] == "lowshelf" and s["q"] == pytest.approx(1 / np.sqrt(2)) for s in r["shelves"])
        assert r["harmonics_gain"] == pytest.approx(10 ** (r["harmonics_extra_db"] / 20))
    extra = [r["harmonics_extra_db"] for r in rows]
    assert all(b >= a - 1e-9 for a, b in zip(extra, extra[1:]))       # never less as the volume drops
    data = json.loads(json.dumps(table, allow_nan=False))
    assert data["sample_rate"] == 48000 and BoomSoundSpec.from_dict(data["spec"]) == BoomSoundSpec()


def test_table_takes_custom_volumes_and_checks_inputs():
    table = compensation_table(BoomSoundSpec(), 44100, (-6.0, -12.0))
    assert [r["volume_db"] for r in table["rows"]] == [-6, -12] and table["sample_rate"] == 44100
    with pytest.raises(ValueError, match="volumes"):
        compensation_table(volumes=())
    with pytest.raises(ValueError, match="BoomSoundSpec"):
        compensation_table(LoudnessSpec())
    with pytest.raises(ValueError, match="volume_db"):
        compensation_table(volumes=(1.0,))