from io import BytesIO

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from backend.dsp.audio_engine import AudioBuffer
from backend.dsp.filters import FilterChain, FilterSpec

from backend.api.main import app


client = TestClient(app)


# Helper functions

def create_test_audio(channels=1):
    sample_rate = 44100
    duration = 3
    frequency = 60

    t = np.arange(sample_rate * duration) / sample_rate
    samples = 0.5 * np.sin(2 * np.pi * frequency * t)

    if channels == 2:
        samples = np.column_stack((samples, samples))

    audio = BytesIO()
    sf.write(audio, samples, sample_rate, format="WAV")
    audio.seek(0)

    return audio


def upload_test_audio(channels=1):
    response = client.post(
        "/tracks",
        files={
            "file": (
                "test.wav",
                create_test_audio(channels),
                "audio/wav"
            )
        }
    )

    assert response.status_code == 200

    return response.json()


# Basic endpoints

def test_home():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "message": "boomSound API is running"
    }


def test_preset():
    response = client.get("/preset")

    assert response.status_code == 200

    data = response.json()

    assert data["defaults"]["body_peak_db"] == 4
    assert data["defaults"]["loudness"]["speaker_cutoff_hz"] == 80
    assert data["defaults"]["bass"]["spectral"]["harmonics_gain_db"] == -6

    assert data["ranges"]["speaker_cutoff_hz"]["min"] == 30
    assert data["ranges"]["speaker_cutoff_hz"]["max"] == 250

    assert data["ranges"]["dry_bass_mode"]["options"] == [
        "full", "attenuated", "cut"
    ]


# Audio upload

def test_upload_track():
    data = upload_test_audio()

    assert "track_id" in data
    assert data["sample_rate"] == 48000
    assert data["duration"] == 3
    assert data["channels"] == 1


def test_invalid_audio():
    response = client.post(
        "/tracks",
        files={"file": ("test.txt", b"Not an audio file", "text/plain")}
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid or unsupported audio file"


def test_missing_file():
    response = client.post("/tracks")

    assert response.status_code == 422


# Invalid render requests

def test_track_not_found():
    response = client.post(
        "/tracks/nonexistent/render",
        json={"start": 0, "seconds": 2}
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Track not found"


@pytest.mark.parametrize("parameters", [
    {"start": -1},
    {"seconds": 0},
    {"seconds": 31},
    {"speaker_cutoff_hz": 29},
    {"speaker_cutoff_hz": 251},
    {"spec": {"harmonics_gain_db": -16}},
    {"spec": {"harmonics_gain_db": 1}},
    {"spec": {"body_peak_db": -1}},
    {"spec": {"body_peak_db": 13}},
    {"spec": {"dry_bass_mode": "invalid"}}
])
def test_invalid_parameters(parameters):
    response = client.post(
        "/tracks/nonexistent/render",
        json=parameters
    )

    assert response.status_code == 422


@pytest.mark.parametrize("start, seconds", [
    (5, 1),
    (2, 2)
])
def test_invalid_excerpt(start, seconds):
    track_id = upload_test_audio()["track_id"]

    response = client.post(
        f"/tracks/{track_id}/render",
        json={"start": start, "seconds": seconds}
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid excerpt boundaries"


# Audio rendering

@pytest.mark.parametrize(
    "cutoff, mode, fft_size, highpass, bass_db, channels",
    [
        (80, "full", 8192, False, None, 1),
        (30, "attenuated", 32768, True, -6, 1),
        (250, "cut", 8192, True, None, 2)
    ]
)
def test_render(cutoff, mode, fft_size, highpass, bass_db, channels):
    track = upload_test_audio(channels)
    track_id = track["track_id"]

    assert track["channels"] == channels

    response = client.post(
        f"/tracks/{track_id}/render",
        json={
            "start": 0.5,
            "seconds": 2,
            "speaker_cutoff_hz": cutoff,
            "spec": {
                "harmonics_gain_db": -3,
                "body_peak_db": 6,
                "dry_bass_mode": mode
            }
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["track_id"] == track_id
    assert data["duration"] == 2
    assert data["sample_rate"] == 48000

    assert data["dry_frames"] == 96000
    assert data["harmonics_frames"] == 96000

    # DSP configuration

    spec = data["compensation"]["spec"]
    spectral = spec["bass"]["spectral"]

    assert spectral["cutoff_hz"] == cutoff
    assert spectral["fft_size"] == fft_size
    assert spectral["harmonics_gain_db"] == -3
    assert spectral["highpass_dry"] == highpass
    assert spectral["dry_bass_db"] == bass_db

    assert spec["body_peak_db"] == 6
    assert spec["loudness"]["speaker_cutoff_hz"] == cutoff

    # Loudness compensation

    rows = data["compensation"]["rows"]

    assert data["compensation_rows"] == 61
    assert len(rows) == 61

    assert [row["volume_db"] for row in rows] == list(
        range(0, -61, -1)
    )

    assert rows[0]["gain"] == 1
    assert rows[0]["harmonics_gain"] == 1
    assert rows[0]["shelves"] == []

    assert rows[-1]["gain"] == pytest.approx(0.001)

    # Exported audio files

    audio_files = {}

    for name in ["dry", "harmonics", "preview", "original_cut"]:
        audio_response = client.get(data[f"{name}_url"])

        assert audio_response.status_code == 200

        audio = BytesIO(audio_response.content)

        info = sf.info(audio)

        assert info.format == "FLAC"
        assert info.subtype == "PCM_24"
        assert info.samplerate == 48000
        assert info.frames == 96000
        assert info.channels == channels

        audio.seek(0)

        samples, sample_rate = sf.read(audio, always_2d=True)

        assert sample_rate == 48000
        assert np.all(np.isfinite(samples))
        assert np.max(np.abs(samples)) <= 0.900001

        audio_files[name] = samples

    # Headroom and preview consistency

    assert 0 < data["headroom_gain"] <= 1
    assert data["safe_mix_peak_bound"] <= 0.900001

    np.testing.assert_allclose(
        audio_files["preview"],
        audio_files["dry"] + audio_files["harmonics"],
        atol=5e-7,
        rtol=0
    )

    # Check the compensated signal at every volume level.

    max_peak = 0.0

    for row in rows:
        mixed = row["gain"] * (
            audio_files["dry"]
            + row["harmonics_gain"] * audio_files["harmonics"]
        )

        filters = [
            FilterSpec(
                "low_shelf",
                shelf["frequency"],
                gain_db=shelf["gain_db"],
                q=shelf["q"]
            )
            for shelf in row["shelves"]
        ]

        audio = AudioBuffer(mixed, 48000)
        compensated = FilterChain(filters).apply(audio)

        max_peak = max(max_peak, compensated.peak)

        assert compensated.peak <= 1.0, (
            f"Clipping at {row['volume_db']} dB"
        )

    print(f"\nCutoff: {cutoff} Hz, maximum peak: {max_peak:.6f}")


def test_cors():
    origin = "http://localhost:5500"

    response = client.options(
        "/tracks",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST"
        }
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin