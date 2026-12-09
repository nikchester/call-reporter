import json
import wave
from pathlib import Path

import pytest

from call_reporter import cli, whispercpp
from call_reporter.audio import MediaError
from call_reporter.whispercpp import build_command, ggml_model_name, parse_json


def _wav(path: Path, seconds: float = 1.0) -> Path:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * int(16000 * seconds))
    return path


def test_ggml_model_name():
    assert ggml_model_name("large-v3-turbo") == "large-v3-turbo-q8_0"
    assert ggml_model_name("medium") == "medium"


def test_build_command_gpu_vad_and_cpu():
    cmd = build_command(Path("cli"), Path("m.bin"), Path("vad.bin"), Path("a.wav"), Path("out"),
                        language="ru", beam_size=1, threads=6, gpu=True)
    assert cmd[cmd.index("-l") + 1] == "ru"
    assert cmd[cmd.index("-bs") + 1] == "1"
    assert cmd[cmd.index("-vm") + 1] == "vad.bin" and "--vad" in cmd
    assert "-oj" in cmd and "-pp" in cmd and "-ng" not in cmd
    cpu = build_command(Path("cli"), Path("m.bin"), None, Path("a.wav"), Path("out"),
                        language=None, beam_size=5, threads=6, gpu=False)
    assert "-ng" in cpu and "--vad" not in cpu and cpu[cpu.index("-l") + 1] == "auto"


def test_parse_json_offsets_and_noise(tmp_path):
    p = tmp_path / "out.json"
    p.write_text(json.dumps({
        "result": {"language": "ru"},
        "transcription": [
            {"offsets": {"from": 0, "to": 1380}, "text": " сделаю все это."},
            {"offsets": {"from": 1500, "to": 2000}, "text": " [BLANK_AUDIO]"},
            {"offsets": {"from": 2000, "to": 2100}, "text": "  "},
            {"offsets": {"from": 179120, "to": 179990}, "text": " Хорошо."},
        ],
    }, ensure_ascii=False), encoding="utf-8")
    segs, lang = parse_json(p)
    assert lang == "ru"
    assert [(s.start, s.text) for s in segs] == [(0.0, "сделаю все это."), (179.12, "Хорошо.")]


def test_transcribe_runs_cli_and_reports_progress(tmp_path, monkeypatch):
    wav = _wav(tmp_path / "a.wav", seconds=10)

    class FakePopen:
        def __init__(self, cmd, **kw):
            out = Path(cmd[cmd.index("-of") + 1]).with_suffix(".json")
            out.write_text(json.dumps({"result": {"language": "ru"},
                                       "transcription": [{"offsets": {"from": 0, "to": 900}, "text": "Привет"}]}),
                           encoding="utf-8")
            self.stderr = iter(["whisper_print_progress_callback: progress =  50%\n",
                                "whisper_print_progress_callback: progress = 100%\n"])

        def wait(self):
            return 0

    monkeypatch.setattr(whispercpp.subprocess, "Popen", FakePopen)
    seen = []
    segs, lang = whispercpp.transcribe(wav, cli=Path("cli"), model=Path("m"), vad=None,
                                       on_progress=lambda d, t: seen.append((d, t)))
    assert [s.text for s in segs] == ["Привет"] and lang == "ru"
    assert seen == [(5.0, 10.0), (10.0, 10.0)]


def test_transcribe_failure_includes_stderr_tail(tmp_path, monkeypatch):
    wav = _wav(tmp_path / "a.wav")

    class FailingPopen:
        def __init__(self, cmd, **kw):
            self.stderr = iter(["ggml_vulkan: device lost\n"])

        def wait(self):
            return 3

    monkeypatch.setattr(whispercpp.subprocess, "Popen", FailingPopen)
    with pytest.raises(whispercpp.WhisperCppError, match="device lost"):
        whispercpp.transcribe(wav, cli=Path("cli"), model=Path("m"), vad=None)


def test_resolve_engine(monkeypatch):
    monkeypatch.setattr(cli, "find_whisper_cli", lambda: None)
    assert cli.resolve_engine("auto") == "faster-whisper"
    assert cli.resolve_engine("faster-whisper") == "faster-whisper"
    with pytest.raises(MediaError, match="build-whisper-cpp"):
        cli.resolve_engine("whisper-cpp")
    monkeypatch.setattr(cli, "find_whisper_cli", lambda: Path("whisper-cli.exe"))
    assert cli.resolve_engine("auto") == "whisper-cpp"
    assert cli.resolve_engine("faster-whisper") == "faster-whisper"


def test_download_skips_existing(tmp_path):
    f = tmp_path / "m.bin"
    f.write_bytes(b"x")
    assert whispercpp.download("http://invalid.invalid/m.bin", f) == f


def test_build_script_is_ascii():
    script = Path(__file__).parents[1] / "scripts" / "build-whisper-cpp.cmd"
    script.read_bytes().decode("ascii")
