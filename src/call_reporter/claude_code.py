"""Write the report through the local Claude Code CLI (`claude -p`).

Usage goes to the Claude plan Claude Code is signed in with, so no API key or Console account is needed.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Callable, Iterable

from .report import SYSTEM_PROMPT, CallMeta, ReportError, build_user_message, clean_report, default_template

TIMEOUT_SECONDS = 30 * 60


def find_claude() -> str:
    path = shutil.which("claude")
    if not path:
        raise ReportError(
            "Claude Code (`claude`) not found in PATH. Install it (https://claude.com/claude-code) "
            "and sign in, or use `--backend api` / `--backend prompt`."
        )
    return path


def build_command(claude: str, model: str | None, effort: str | None) -> list[str]:
    cmd = [
        claude, "-p",
        "--system-prompt", SYSTEM_PROMPT,  # replaces the coding-agent prompt: we only need text
        "--tools", "",                     # no tools: the transcript is data, nothing to run
        "--strict-mcp-config",             # skip the user's MCP servers: faster start, nothing to call
        "--disable-slash-commands",
        "--no-session-persistence",        # don't litter the session history with reports
        "--output-format", "json",
    ]
    if model:
        cmd += ["--model", model]
    if effort:
        cmd += ["--effort", effort]
    return cmd


def child_env(strip: Iterable[str] = ()) -> dict[str, str]:
    """Environment for `claude`. Keys in `strip` (e.g. ANTHROPIC_API_KEY loaded from this project's .env)
    are removed so Claude Code uses its own sign-in instead of switching to per-token API billing."""
    env = dict(os.environ)
    for key in strip:
        env.pop(key, None)
    return env


def parse_output(stdout: str, stderr: str, returncode: int) -> str:
    data = None
    for line in reversed(stdout.strip().splitlines()):  # the result object is the last JSON line
        try:
            data = json.loads(line)
            break
        except json.JSONDecodeError:
            continue
    if not isinstance(data, dict):
        detail = (stderr or stdout).strip()[-800:] or f"exit code {returncode}"
        raise ReportError(f"Claude Code failed: {detail}")
    result = (data.get("result") or "").strip()
    if data.get("is_error") or data.get("subtype", "success") != "success":
        raise ReportError(f"Claude Code returned an error: {result or data.get('subtype') or 'unknown'}")
    report = clean_report(result)
    if not report:
        raise ReportError("Claude Code returned an empty answer.")
    return report


def generate_report_claude_code(
    transcript: str,
    meta: CallMeta,
    *,
    template: str | None = None,
    model: str | None = None,
    effort: str | None = None,
    strip_env: Iterable[str] = (),
    on_tick: Callable[[float], None] | None = None,
) -> str:
    cmd = build_command(find_claude(), model, effort)
    user_message = build_user_message(transcript, meta, template or default_template())

    outcome: dict = {}

    def run() -> None:
        # Neutral working dir: no project CLAUDE.md or settings from wherever the user ran us.
        with tempfile.TemporaryDirectory(prefix="call-report-cc-") as cwd:
            try:
                outcome["proc"] = subprocess.run(
                    cmd, input=user_message,  # via stdin: a transcript can exceed the command-line limit
                    capture_output=True, text=True, encoding="utf-8", errors="replace",
                    cwd=cwd, env=child_env(strip_env), timeout=TIMEOUT_SECONDS,
                )
            except Exception as e:  # noqa: BLE001 - re-raised in the caller's thread
                outcome["error"] = e

    started = time.monotonic()
    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    while worker.is_alive():
        worker.join(1)
        if on_tick:
            on_tick(time.monotonic() - started)

    if isinstance(outcome.get("error"), subprocess.TimeoutExpired):
        raise ReportError(f"Claude Code did not answer within {TIMEOUT_SECONDS // 60} minutes.")
    if "error" in outcome:
        raise outcome["error"]
    proc = outcome["proc"]
    return parse_output(proc.stdout, proc.stderr, proc.returncode)
