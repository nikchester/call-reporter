import json
import subprocess

import pytest

from call_reporter import claude_code
from call_reporter.claude_code import build_command, child_env, generate_report_claude_code, parse_output
from call_reporter.report import SYSTEM_PROMPT, CallMeta, ReportError, build_prompt_file, clean_report

META = CallMeta(source_file="sync.mp4", duration="00:10:00")


def _ok(result: str) -> str:
    return json.dumps({"type": "result", "subtype": "success", "is_error": False, "result": result})


def test_build_command_disables_tools_and_mcp():
    cmd = build_command("claude", None, "high")
    assert cmd[:2] == ["claude", "-p"]
    assert cmd[cmd.index("--tools") + 1] == ""
    assert cmd[cmd.index("--system-prompt") + 1] == SYSTEM_PROMPT
    assert "--strict-mcp-config" in cmd and "--no-session-persistence" in cmd
    assert cmd[cmd.index("--output-format") + 1] == "json"
    assert cmd[cmd.index("--effort") + 1] == "high"
    assert "--model" not in cmd
    assert build_command("claude", "opus", None)[-2:] == ["--model", "opus"]


def test_child_env_strips_only_given_keys(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("KEEP_ME", "1")
    assert "ANTHROPIC_API_KEY" in child_env()
    env = child_env(["ANTHROPIC_API_KEY"])
    assert "ANTHROPIC_API_KEY" not in env and env["KEEP_ME"] == "1"


def test_parse_output_success_and_fence():
    assert parse_output(_ok("```markdown\n# Отчёт\n```"), "", 0) == "# Отчёт"
    # warnings before the JSON line are tolerated
    assert parse_output("some warning\n" + _ok("# Отчёт"), "", 0) == "# Отчёт"


def test_parse_output_errors():
    err = json.dumps({"type": "result", "subtype": "success", "is_error": True, "result": "Not logged in"})
    with pytest.raises(ReportError, match="Not logged in"):
        parse_output(err, "", 1)
    with pytest.raises(ReportError, match="boom"):
        parse_output("", "boom", 1)
    with pytest.raises(ReportError, match="empty"):
        parse_output(_ok("  "), "", 0)


def test_generate_passes_transcript_via_stdin(monkeypatch):
    seen = {}

    def fake_run(cmd, **kw):
        seen.update(kw, cmd=cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=_ok("# Отчёт"), stderr="")

    monkeypatch.setattr(claude_code, "find_claude", lambda: "claude")
    monkeypatch.setattr(claude_code.subprocess, "run", fake_run)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-from-dotenv")
    report = generate_report_claude_code("[00:00:01] Привет", META, strip_env=["ANTHROPIC_API_KEY"])
    assert report == "# Отчёт"
    assert "[00:00:01] Привет" in seen["input"]
    assert "ANTHROPIC_API_KEY" not in seen["env"]


def test_clean_report_keeps_inner_code_blocks():
    text = "# Отчёт\n\n```\ncode\n```"
    assert clean_report(text) == text


def test_prompt_file_has_rules_and_transcript():
    text = build_prompt_file("[00:00:01] Привет", META)
    assert text.startswith(SYSTEM_PROMPT.strip()[:40])
    assert "<transcript>\n[00:00:01] Привет\n</transcript>" in text
