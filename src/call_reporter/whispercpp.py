"""Speech-to-text with whisper.cpp's `whisper-cli` (Vulkan build: runs on AMD/Intel/NVIDIA GPUs, iGPUs included).

On a laptop iGPU (Radeon Vega, Ryzen 5 5500U) this is ~2.5x faster than faster-whisper on the CPU:
about 19 minutes per hour of audio with large-v3-turbo q8_0, beam 1 and Silero VAD.
Build the binary with scripts/build-whisper-cpp.cmd; models are downloaded on first use.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import wave
from collections import deque
from pathlib import Path
from typing import Callable

from .transcribe import Segment

PROJECT_ROOT = Path(__file__).resolve().parents[2]
HOME = Path(os.environ.get("CALL_REPORT_WHISPER_CPP_HOME", PROJECT_ROOT / ".whisper-cpp"))
EXE = "whisper-cli.exe" if sys.platform == "win32" else "whisper-cli"

MODEL_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-{name}.bin"
VAD_MODEL = "ggml-silero-v5.1.2.bin"
VAD_URL = f"https://huggingface.co/ggml-org/whisper-vad/resolve/main/{VAD_MODEL}"

_PROGRESS = re.compile(r"progress\s*=\s*(\d+)%")
_NON_SPEECH = re.compile(r"^\s*[\[(][^\])]*[\])]\s*$")  # "[BLANK_AUDIO]", "(музыка)"


class WhisperCppError(RuntimeError):
    """whisper-cli is missing or failed."""


def find_whisper_cli() -> Path | None:
    explicit = os.environ.get("CALL_REPORT_WHISPER_CLI")
    if explicit:
        return Path(explicit) if Path(explicit).is_file() else None
    local = HOME / "bin" / EXE
    if local.is_file():
        return local
    found = shutil.which("whisper-cli")
    return Path(found) if found else None


def ggml_model_name(whisper_model: str) -> str:
    """faster-whisper's default name -> the 8-bit whisper.cpp file (same quality class as its int8 CPU model)."""
    return "large-v3-turbo-q8_0" if whisper_model == "large-v3-turbo" else whisper_model


def download(url: str, dest: Path, log: Callable[[str], None] = lambda _m: None, attempts: int = 6) -> Path:
    """Download with resume: Hugging Face downloads of ~1 GB do get reset mid-way."""
    if dest.is_file():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    log(f"      Скачиваю {dest.name}…")
    for attempt in range(1, attempts + 1):
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                if have and resp.status != 206:  # server ignored Range: start over
                    have = 0
                total = have + int(resp.headers.get("Content-Length") or 0)
                with open(part, "ab" if have else "wb") as f:
                    while chunk := resp.read(1 << 20):
                        f.write(chunk)
                        have += len(chunk)
                        if total:
                            print(f"\r      {have / 2**20:6.0f} / {total / 2**20:.0f} МБ", end="",
                                  file=sys.stderr, flush=True)
            if total and have < total:
                raise urllib.error.URLError("connection closed early")
            print(file=sys.stderr)
            part.replace(dest)
            return dest
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            if attempt == attempts:
                raise WhisperCppError(f"download failed: {url}: {e}") from e
            time.sleep(min(30, 2 ** attempt))
    raise AssertionError("unreachable")


def ensure_models(whisper_model: str, log: Callable[[str], None] = lambda _m: None) -> tuple[Path, Path]:
    name = ggml_model_name(whisper_model)
    model = download(MODEL_URL.format(name=name), HOME / "models" / f"ggml-{name}.bin", log)
    vad = download(VAD_URL, HOME / "models" / VAD_MODEL, log)
    return model, vad


def build_command(cli: Path, model: Path, vad: Path | None, wav: Path, out_base: Path, *,
                  language: str | None, beam_size: int, threads: int, gpu: bool) -> list[str]:
    cmd = [
        str(cli), "-m", str(model), "-f", str(wav),
        "-l", language or "auto",
        "-t", str(threads),
        "-bs", str(beam_size),
        "-pp",                     # progress lines on stderr
        "-oj", "-of", str(out_base),
    ]
    if vad:
        cmd += ["--vad", "-vm", str(vad)]  # skip silence; timestamps stay on the original timeline
    if not gpu:
        cmd.append("-ng")
    return cmd


def parse_json(path: Path) -> tuple[list[Segment], str | None]:
    data = json.loads(path.read_text(encoding="utf-8"))
    segments = []
    for item in data.get("transcription", []):
        text = item.get("text", "").strip()
        if not text or _NON_SPEECH.match(text):
            continue
        off = item["offsets"]
        segments.append(Segment(start=off["from"] / 1000, end=off["to"] / 1000, text=text))
    return segments, data.get("result", {}).get("language")


def wav_duration(wav: Path) -> float:
    with wave.open(str(wav), "rb") as w:
        return w.getnframes() / w.getframerate()


def transcribe(
    wav: Path,
    *,
    cli: Path,
    model: Path,
    vad: Path | None,
    language: str | None = "ru",
    beam_size: int = 1,
    threads: int = 4,
    gpu: bool = True,
    on_progress: Callable[[float, float | None], None] | None = None,
) -> tuple[list[Segment], str | None]:
    duration = wav_duration(wav)
    with tempfile.TemporaryDirectory(prefix="call-report-wcpp-") as tmp:
        out_base = Path(tmp) / "out"
        cmd = build_command(cli, model, vad, wav, out_base, language=language,
                            beam_size=beam_size, threads=threads, gpu=gpu)
        tail: deque[str] = deque(maxlen=25)
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                text=True, encoding="utf-8", errors="replace")
        assert proc.stderr is not None
        for line in proc.stderr:
            tail.append(line.rstrip())
            m = _PROGRESS.search(line)
            if m and on_progress:
                on_progress(duration * int(m.group(1)) / 100, duration)
        rc = proc.wait()
        json_path = out_base.with_suffix(".json")
        if rc != 0 or not json_path.is_file():
            raise WhisperCppError(f"whisper-cli exited with code {rc}:\n" + "\n".join(tail))
        return parse_json(json_path)
