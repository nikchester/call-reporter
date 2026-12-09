from pathlib import Path

from call_reporter.audio import _parse_time, extract_audio_cmd
from call_reporter.cli import build_parser, output_dir_for


def test_output_dir_defaults_next_to_video():
    assert output_dir_for(Path("C:/rec/call.mp4"), None, many=False) == Path("C:/rec/call_report")


def test_output_dir_explicit_single_and_many():
    out = Path("C:/out")
    assert output_dir_for(Path("C:/rec/a.mp4"), out, many=False) == out
    assert output_dir_for(Path("C:/rec/a.mp4"), out, many=True) == out / "a_report"


def test_parser_defaults():
    args = build_parser().parse_args(["a.mp4"])
    assert args.videos == [Path("a.mp4")]
    assert args.effort in {"low", "medium", "high", "xhigh", "max"}
    assert not args.transcript_only


def test_extract_audio_cmd_is_16k_mono():
    cmd = extract_audio_cmd("ffmpeg", Path("in.mp4"), Path("out.wav"))
    assert cmd[0] == "ffmpeg" and cmd[-1] == "out.wav"
    assert ["-ac", "1"] == cmd[cmd.index("-ac"):cmd.index("-ac") + 2]
    assert "16000" in cmd and "-vn" in cmd


def test_parse_time_ignores_bogus_dates():
    assert _parse_time({}) is None
    assert _parse_time({"creation_time": "1970-01-01T00:00:00.000000Z"}) is None
    assert _parse_time({"creation_time": "2026-12-09T08:30:00.000000Z"}).year == 2026


def test_report_bat_is_ascii_and_avoids_trailing_backslash_quote():
    bat = (Path(__file__).parents[1] / "report.bat").read_bytes()
    bat.decode("ascii")  # cmd misparses multi-byte characters after chcp 65001
    commands = [ln.strip() for ln in bat.decode().splitlines() if ln.strip() and not ln.strip().startswith("rem")]
    assert 'cd /d "%~dp0"' in commands
    assert not any('"%~dp0"' in c and c.startswith("uv ") for c in commands)


def test_no_files_prints_hint(capsys):
    from call_reporter.cli import main

    assert main([]) == 2
    assert "report.bat" in capsys.readouterr().err
