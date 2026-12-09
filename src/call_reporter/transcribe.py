"""Speech-to-text with faster-whisper (runs locally, CPU or CUDA)."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

DEFAULT_WHISPER_MODEL = "large-v3-turbo"


@dataclass
class Segment:
    start: float
    end: float
    text: str


def format_ts(seconds: float) -> str:
    s = max(0, int(seconds))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def _default_threads() -> int:
    # CTranslate2 gains little from SMT siblings; use roughly the physical core count.
    logical = os.cpu_count() or 4
    return max(1, logical // 2) if logical >= 4 else logical


def load_wav_16k_mono(path: Path):
    """Read the 16 kHz mono s16le WAV written by audio.extract_audio into float32 [-1, 1].

    Passing samples (not a path) to faster-whisper keeps PyAV out of the decode path:
    its API changes between releases have broken faster-whisper's own decoder before.
    """
    import wave

    import numpy as np

    with wave.open(str(path), "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2):
            raise ValueError(f"{path.name}: expected 16 kHz mono 16-bit WAV")
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def transcribe(
    audio: Path,
    *,
    model_size: str = DEFAULT_WHISPER_MODEL,
    language: str | None = "ru",
    beam_size: int = 5,
    device: str = "auto",
    compute_type: str = "auto",
    on_progress: Callable[[float, float | None], None] | None = None,
) -> tuple[list[Segment], str]:
    """Return (segments, detected_language). on_progress(processed_seconds, total_seconds)."""
    from faster_whisper import WhisperModel  # heavy import: keep it out of CLI start-up

    model = WhisperModel(model_size, device=device, compute_type=compute_type,
                         cpu_threads=_default_threads())
    segments_iter, info = model.transcribe(
        load_wav_16k_mono(audio),
        language=language or None,
        beam_size=beam_size,
        vad_filter=True,  # skip silence: faster, and fewer hallucinated phrases
        condition_on_previous_text=False,  # avoids repetition loops on long recordings
    )
    result: list[Segment] = []
    for seg in segments_iter:  # generator: decoding happens while we iterate
        text = seg.text.strip()
        if text:
            result.append(Segment(start=seg.start, end=seg.end, text=text))
        if on_progress:
            on_progress(seg.end, info.duration)
    return result, info.language


def transcript_text(segments: list[Segment]) -> str:
    return "\n".join(f"[{format_ts(s.start)}] {s.text}" for s in segments)


def save_transcript(segments: list[Segment], out_dir: Path, meta: dict) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "transcript.json"
    txt_path = out_dir / "transcript.txt"
    json_path.write_text(
        json.dumps({"meta": meta, "segments": [asdict(s) for s in segments]},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    txt_path.write_text(transcript_text(segments) + "\n", encoding="utf-8")
    return json_path, txt_path


def load_transcript(json_path: Path) -> tuple[list[Segment], dict]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    return [Segment(**s) for s in data["segments"]], data.get("meta", {})
