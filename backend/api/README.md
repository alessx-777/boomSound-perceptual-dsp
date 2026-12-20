# boomSound API

FastAPI backend connecting the DSP engine to the web frontend.

The server handles audio uploads, DSP configuration, offline rendering
and loudness compensation data.

## Installation

From the repository root, install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Start the server

```bash
python -m uvicorn backend.api.main:app --reload
```

Server: http://127.0.0.1:8000

Interactive API documentation: http://127.0.0.1:8000/docs

## Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | / | Check server status |
| GET | /preset | Get default DSP settings and parameter ranges |
| POST | /tracks | Upload an audio file |
| POST | /tracks/{track_id}/render | Render an audio excerpt |
| GET | /files/{render_id}/{filename} | Retrieve rendered audio |

## Audio upload

POST /tracks

Send the audio file as multipart/form-data using the field `file`.

Response:

```json
{
    "track_id": "unique-track-id",
    "duration": 120,
    "sample_rate": 48000,
    "channels": 2
}
```

Audio is resampled to 48 kHz while preserving the number of channels
for supported mono and stereo inputs.

## Render

POST /tracks/{track_id}/render

Example request:

```json
{
    "start": 60,
    "seconds": 20,
    "speaker_cutoff_hz": 80,
    "spec": {
        "harmonics_gain_db": -6,
        "body_peak_db": 4,
        "dry_bass_mode": "full"
    }
}
```

### Parameters

| Parameter | Default | Range |
|-----------|---------|-------|
| start | 0 s | >= 0 |
| seconds | 20 s | 1 to 30 |
| speaker_cutoff_hz | 80 Hz | 30 to 250 |
| harmonics_gain_db | -6 dB | -15 to 0 |
| body_peak_db | 4 dB | 0 to 12 |
| dry_bass_mode | full | full, attenuated, cut |

The FFT size is automatically increased when required by low cutoff
frequencies.

### Rendered files

The response contains four audio URLs:

| Field | Description |
|-------|-------------|
| dry_url | Main processed signal |
| harmonics_url | Generated harmonics |
| preview_url | Dry signal + harmonics at 0 dB |
| original_cut_url | Original signal with speaker simulation |

All files are exported as 24-bit FLAC at 48 kHz.

The speaker simulation is already applied to the rendered files.
The frontend should not apply the same high-pass filter again.

A common gain is applied to preserve the relative levels of the signals
and provide headroom.

The dry_peak, harmonics_peak and DSP report describe the signals
before speaker simulation and headroom adjustment.

The safe_mix_peak_bound refers to the uncompensated mix at 0 dB.

## Loudness compensation

The render response includes a compensation table with 61 rows,
covering volume levels from 0 to -60 dB.

Each row contains:

- volume_db
- gain
- harmonics_gain
- shelves

The frontend reconstructs the compensated signal using:

    output = EQ(gain * (dry + harmonics_gain * harmonics))

The dry and harmonics sources must start at the same time.

Audio URLs are relative to the backend server address.

## CORS

Requests from localhost and 127.0.0.1 are allowed for local frontend
development.

## Tests

Run API tests:

```bash
python -m pytest tests/test_api.py -v
```

Run the complete project test suite:

```bash
python -m pytest -q
```

## Current limitations

- Uploaded tracks are stored in RAM.
- Rendered files are stored in a temporary directory.
- Tracks and renders are not persistent after server restart.
- Resource usage increases with repeated uploads and renders.
- Headroom has been tested with synthetic signals, but clipping
  prevention is not guaranteed for every possible input.
- Speaker simulation and browser playback integration still need
  final validation.

## Planned endpoints

- Audio export
- Blind comparison
- Vote collection
- EQ designer