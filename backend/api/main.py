import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from uuid import uuid4

import soundfile as sf
from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.dsp.audio_engine import AudioBuffer, load_audio, conform
from backend.dsp.filters import FilterChain, FilterSpec
from backend.dsp.pipeline import BoomSoundSpec, stems, compensation_table


SAMPLE_RATE = 48000
MAX_PEAK = 0.9
DRY_BASS_ATTENUATION_DB = -6.0

app = FastAPI(title="boomSound API")

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["GET", "POST"],
    allow_headers=["*"]
)

tracks: dict[str, AudioBuffer] = {}

render_directory = TemporaryDirectory(prefix="boomsound-")
render_root = Path(render_directory.name)

app.mount("/files", StaticFiles(directory=render_root), name="files")


# Request models

class RenderOverrides(BaseModel):
    harmonics_gain_db: float | None = Field(default=None, ge=-15, le=0)
    body_peak_db: float | None = Field(default=None, ge=0, le=12)
    dry_bass_mode: Literal["full", "attenuated", "cut"] = "full"


class RenderRequest(BaseModel):
    start: float = Field(default=0, ge=0, allow_inf_nan=False)
    seconds: float = Field(default=20, ge=1, le=30)

    speaker_cutoff_hz: float = Field(
        default=BoomSoundSpec().loudness.speaker_cutoff_hz,
        ge=30,
        le=250
    )

    spec: RenderOverrides = Field(default_factory=RenderOverrides)


# Helper functions

def extract_excerpt(audio: AudioBuffer, start: float, seconds: float) -> AudioBuffer:
    if start >= audio.duration:
        raise HTTPException(
            status_code=400,
            detail="Invalid excerpt boundaries"
        )

    start_frame = int(start * audio.sample_rate)
    end_frame = int((start + seconds) * audio.sample_rate)

    if start_frame >= end_frame or end_frame > audio.frames:
        raise HTTPException(
            status_code=400,
            detail="Invalid excerpt boundaries"
        )

    samples = audio.samples[start_frame:end_frame]

    return AudioBuffer(samples, audio.sample_rate)


def build_spec(request: RenderRequest, sample_rate: int) -> BoomSoundSpec:
    config = BoomSoundSpec().to_dict()
    spectral = config["bass"]["spectral"]
    overrides = request.spec

    spectral["cutoff_hz"] = request.speaker_cutoff_hz
    config["loudness"]["speaker_cutoff_hz"] = request.speaker_cutoff_hz

    if overrides.harmonics_gain_db is not None:
        spectral["harmonics_gain_db"] = overrides.harmonics_gain_db

    if overrides.body_peak_db is not None:
        config["body_peak_db"] = overrides.body_peak_db

    if overrides.dry_bass_mode == "full":
        spectral["highpass_dry"] = False
        spectral["dry_bass_db"] = None

    elif overrides.dry_bass_mode == "attenuated":
        spectral["highpass_dry"] = True
        spectral["dry_bass_db"] = DRY_BASS_ATTENUATION_DB

    elif overrides.dry_bass_mode == "cut":
        spectral["highpass_dry"] = True
        spectral["dry_bass_db"] = None

    # Increase FFT resolution for low speaker cutoffs.
    bass_bandwidth = spectral["cutoff_hz"] - spectral["bass_min_hz"]

    while bass_bandwidth * spectral["fft_size"] / sample_rate < 4:
        spectral["fft_size"] *= 2

    return BoomSoundSpec.from_dict(config)


# API endpoints

@app.get("/")
def home() -> dict:
    return {"message": "boomSound API is running"}


@app.get("/preset")
def get_preset() -> dict:
    return {
        "defaults": BoomSoundSpec().to_dict(),
        "ranges": {
            "speaker_cutoff_hz": {"min": 30, "max": 250},
            "harmonics_gain_db": {"min": -15, "max": 0},
            "body_peak_db": {"min": 0, "max": 12},
            "volume_db": {"min": -60, "max": 0},
            "dry_bass_mode": {
                "options": ["full", "attenuated", "cut"],
                "default": "full"
            }
        }
    }


@app.post("/tracks")
def upload_track(file: UploadFile) -> dict:
    with TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "upload"

        with path.open("wb") as destination:
            shutil.copyfileobj(file.file, destination)

        try:
            audio = load_audio(path)

            if audio.frames == 0:
                raise ValueError("Empty audio file")

            audio = conform(audio, SAMPLE_RATE, audio.channels)

        except (ValueError, RuntimeError) as error:
            raise HTTPException(
                status_code=400,
                detail="Invalid or unsupported audio file"
            ) from error

    track_id = str(uuid4())
    tracks[track_id] = audio

    return {
        "track_id": track_id,
        "duration": audio.duration,
        "sample_rate": audio.sample_rate,
        "channels": audio.channels
    }


@app.post("/tracks/{track_id}/render")
def render_track(track_id: str, request: RenderRequest) -> dict:
    if track_id not in tracks:
        raise HTTPException(status_code=404, detail="Track not found")

    audio = tracks[track_id]

    excerpt = extract_excerpt(audio, request.start, request.seconds)
    spec = build_spec(request, audio.sample_rate)

    parts = stems(excerpt, spec)
    compensation = compensation_table(spec, audio.sample_rate)

    # Simulate the speaker response.
    speaker = FilterChain([
        FilterSpec("highpass", spec.loudness.speaker_cutoff_hz, order=4)
    ])

    dry_filtered = speaker.apply(parts.dry)
    harmonics_filtered = speaker.apply(parts.harmonics)
    original_cut = speaker.apply(excerpt)

    # Use the same gain for all signals to preserve their relative levels.
    peak_bound = max(
        dry_filtered.peak + harmonics_filtered.peak,
        original_cut.peak
    )

    gain = 1.0

    if peak_bound > MAX_PEAK:
        gain = MAX_PEAK / peak_bound

    dry = dry_filtered.samples * gain
    harmonics = harmonics_filtered.samples * gain
    original = original_cut.samples * gain

    render_id = str(uuid4())
    output_dir = render_root / render_id
    output_dir.mkdir()

    audio_files = {
        "dry.flac": dry,
        "harmonics.flac": harmonics,
        "preview.flac": dry + harmonics,
        "original_cut.flac": original
    }

    for filename, samples in audio_files.items():
        sf.write(
            output_dir / filename,
            samples,
            audio.sample_rate,
            format="FLAC",
            subtype="PCM_24"
        )

    return {
        "track_id": track_id,
        "duration": excerpt.duration,
        "sample_rate": excerpt.sample_rate,
        "dry_frames": parts.dry.frames,
        "harmonics_frames": parts.harmonics.frames,
        "dry_peak": parts.dry.peak,
        "harmonics_peak": parts.harmonics.peak,
        "compensation_rows": len(compensation["rows"]),
        "headroom_gain": gain,
        "safe_mix_peak_bound": peak_bound * gain,
        "report": parts.report.to_dict(),
        "dry_url": f"/files/{render_id}/dry.flac",
        "harmonics_url": f"/files/{render_id}/harmonics.flac",
        "preview_url": f"/files/{render_id}/preview.flac",
        "original_cut_url": f"/files/{render_id}/original_cut.flac",
        "compensation": compensation
    }