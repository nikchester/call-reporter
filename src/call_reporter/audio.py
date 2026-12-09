"""Audio extraction and media metadata via ffmpeg / ffprobe."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


class MediaError(RuntimeError):
    """ffmpeg/ffprobe is missing or failed on the input file."""


@dataclass
class MediaInfo:
    duration: float | None  # seconds
    created: datetime | None  # recording time from container metadata, if present


def _require(tool: str) -> str:
    path = shutil.which(tool)
    if not path:
        raise MediaError(
            f"`{tool}` not found in PATH. Install FFmpeg (e.g. `winget install Gyan.FFmpeg`) "
            "and restart the terminal."
        )
    return path


def extract_audio_cmd(ffmpeg: str, video: Path, wav: Path) -> list[str]:
    """16 kHz mono PCM: the format Whisper resamples to anyway, so the file is small and fast to decode."""
    return [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(video),
        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        str(wav),
    ]


def extract_audio(video: Path, wav: Path) -> Path:
    ffmpeg = _require("ffmpeg")
    proc = subprocess.run(extract_audio_cmd(ffmpeg, video, wav), capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    if proc.returncode != 0 or not wav.exists() or wav.stat().st_size == 0:
        detail = (proc.stderr or "").strip()
        if "does not contain any stream" in detail or "Output file does not contain" in detail:
            raise MediaError(f"{video.name}: no audio track in the file.")
        raise MediaError(f"ffmpeg failed on {video.name}: {detail or 'empty output'}")
    return wav


def probe(video: Path) -> MediaInfo:
    ffprobe = _require("ffprobe")
    proc = subprocess.run(
        [ffprobe, "-v", "error", "-print_format", "json", "-show_format", str(video)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if proc.returncode != 0:
        raise MediaError(f"ffprobe failed on {video.name}: {proc.stderr.strip()}")
    fmt = json.loads(proc.stdout or "{}").get("format", {})
    return MediaInfo(duration=_float(fmt.get("duration")), created=_parse_time(fmt.get("tags", {})))


def _float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_time(tags: dict) -> datetime | None:
    raw = tags.get("creation_time") or tags.get("com.apple.quicktime.creationdate")
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    # Recorders often write a zero/epoch date when they don't know it.
    if dt.year < 2000:
        return None
    return dt.astimezone()
