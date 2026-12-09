from types import SimpleNamespace

import pytest

from call_reporter.report import CallMeta, ReportError, build_user_message, default_template, generate_report


class FakeStream:
    def __init__(self, message, chunks):
        self._message = message
        self.text_stream = iter(chunks)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self._message


class FakeClient:
    """Mimics client.beta.messages.stream(...) and records the request."""

    def __init__(self, message, chunks=()):
        self.kwargs = None
        outer = self

        class _Messages:
            def stream(self, **kwargs):
                outer.kwargs = kwargs
                return FakeStream(message, list(chunks))

        self.beta = SimpleNamespace(messages=_Messages())


def _message(text, stop_reason="end_turn", **extra):
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason=stop_reason, **extra)


META = CallMeta(source_file="sync.mp4", date="09.12.2026 10:00", duration="00:42:10",
                context="синк команды", participants="Анна, Олег")


def test_default_template_is_packaged():
    tpl = default_template()
    assert "## Принятые решения" in tpl and "## Задачи" in tpl


def test_user_message_contains_all_parts():
    msg = build_user_message("[00:00:01] Привет", META, "# Шаблон")
    assert "<transcript>\n[00:00:01] Привет\n</transcript>" in msg
    assert "<report_template>\n# Шаблон\n</report_template>" in msg
    assert "синк команды" in msg and "Анна, Олег" in msg and "00:42:10" in msg


def test_generate_report_request_shape_and_output():
    client = FakeClient(_message("# Отчёт\n\nok"), chunks=["# Отчёт", "\n\nok"])
    seen = []
    report = generate_report("[00:00:01] Привет", META, client=client, on_text=seen.append)
    assert report == "# Отчёт\n\nok"
    assert seen == ["# Отчёт", "\n\nok"]
    kw = client.kwargs
    assert kw["model"] == "claude-opus-5-5"
    assert kw["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in kw["betas"]
    assert kw["output_config"] == {"effort": "high"}
    assert kw["messages"][0]["role"] == "user"


def test_refusal_raises():
    msg = _message("", stop_reason="refusal", stop_details=SimpleNamespace(explanation="policy", category="x"))
    with pytest.raises(ReportError, match="policy"):
        generate_report("t", META, client=FakeClient(msg))


def test_truncated_report_is_marked():
    report = generate_report("t", META, client=FakeClient(_message("# Отчёт", stop_reason="max_tokens")))
    assert "обрезан" in report
