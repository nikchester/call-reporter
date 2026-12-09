"""The report prompt (shared by all backends), the Claude API backend and the prompt-file backend."""

from __future__ import annotations

import re
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    import anthropic

DEFAULT_CLAUDE_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "high"
MAX_TOKENS = 64000

SYSTEM_PROMPT = """\
Ты — опытный секретарь рабочих совещаний и бизнес-аналитик. Тебе дают расшифровку рабочего \
созвона, сделанную автоматическим распознаванием речи. Составь по ней отчёт строго по шаблону.

Правила:
- Опирайся только на расшифровку. Не придумывай факты, имена, сроки, цифры и договорённости.
- Распознавание ошибается в именах, терминах и числах. Исправляй очевидные ошибки по контексту. \
Если не уверен в слове или цифре, поставь после него «(?)».
- В расшифровке нет разметки говорящих. Указывай человека, только если это ясно из контекста \
(обращение по имени, представление, «я сделаю»). Иначе пиши «не назначен» или «не установлен».
- У решений, задач и тем ставь метку времени [ЧЧ:ММ:СС] из расшифровки, чтобы их можно было \
найти в записи.
- Если в разговоре нет материала для раздела, напиши в нём «Не обсуждалось». Раздел не удаляй.
- Пропускай светскую болтовню, технические заминки («меня слышно?») и повторы.
- Пиши кратко и по делу, деловым языком.
- Выведи только отчёт в Markdown: без вступления, пояснений и обрамления в ```.
"""


class ReportError(RuntimeError):
    """Claude did not return a usable report."""


@dataclass
class CallMeta:
    source_file: str
    date: str | None = None
    duration: str | None = None
    context: str | None = None
    participants: str | None = None
    language: str = "ru"


def default_template() -> str:
    return resources.files("call_reporter").joinpath("templates/report_template.md").read_text(
        encoding="utf-8"
    )


def load_template(path: Path | None) -> str:
    return path.read_text(encoding="utf-8") if path else default_template()


def build_user_message(transcript: str, meta: CallMeta, template: str) -> str:
    lines = [f"Файл записи: {meta.source_file}"]
    if meta.date:
        lines.append(f"Дата записи (из метаданных файла, может быть неточной): {meta.date}")
    if meta.duration:
        lines.append(f"Длительность записи: {meta.duration}")
    if meta.participants:
        lines.append(f"Участники (со слов пользователя): {meta.participants}")
    if meta.context:
        lines.append(f"Контекст встречи (со слов пользователя): {meta.context}")
    if meta.language != "ru":
        lines.append(f"Язык отчёта: {meta.language} (переведи заголовки шаблона на этот язык).")
    else:
        lines.append("Язык отчёта: русский.")

    return (
        "<meeting_info>\n" + "\n".join(lines) + "\n</meeting_info>\n\n"
        "<report_template>\n" + template.strip() + "\n</report_template>\n\n"
        "<transcript>\n" + transcript.strip() + "\n</transcript>\n\n"
        "Составь отчёт по шаблону из <report_template> на основе расшифровки из <transcript>."
    )


_FENCE = re.compile(r"\A```[a-zA-Z]*\n(?P<body>.*)\n```\Z", re.DOTALL)


def clean_report(text: str) -> str:
    """Strip whitespace and a ```markdown fence wrapped around the whole answer, if the model added one."""
    text = text.strip()
    m = _FENCE.match(text)
    return m.group("body").strip() if m else text


# --- backend: prompt file for manual use in claude.ai -------------------------------------------

def build_prompt_file(transcript: str, meta: CallMeta, template: str | None = None) -> str:
    return (
        SYSTEM_PROMPT.strip() + "\n\n---\n\n"
        + build_user_message(transcript, meta, template or default_template()) + "\n"
    )


# --- backend: Claude API ------------------------------------------------------------------------

def generate_report(
    transcript: str,
    meta: CallMeta,
    *,
    template: str | None = None,
    model: str = DEFAULT_CLAUDE_MODEL,
    effort: str = DEFAULT_EFFORT,
    client: anthropic.Anthropic | None = None,
    on_text: Callable[[str], None] | None = None,
) -> str:
    """Write the report through the Claude API (billed per token to the Claude Console account)."""
    if client is None:
        import anthropic

        client = anthropic.Anthropic()
    user_message = build_user_message(transcript, meta, template or default_template())

    # Streaming: long transcripts + long reports would otherwise risk HTTP timeouts.
    # Server-side fallback: if the model declines (safety classifier false positive),
    # the API re-runs the request on a fallback model inside the same call.
    with client.beta.messages.stream(
        model=model,
        max_tokens=MAX_TOKENS,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        output_config={"effort": effort},
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    ) as stream:
        for text in stream.text_stream:
            if on_text:
                on_text(text)
        message = stream.get_final_message()

    if message.stop_reason == "refusal":
        details = getattr(message, "stop_details", None)
        reason = getattr(details, "explanation", None) or getattr(details, "category", None) or "no details"
        raise ReportError(f"Claude declined to write the report: {reason}")

    report = clean_report("".join(block.text for block in message.content if block.type == "text"))
    if not report:
        raise ReportError(f"Empty response from Claude (stop_reason={message.stop_reason}).")
    if message.stop_reason == "max_tokens":
        report += "\n\n> ⚠️ Отчёт обрезан: достигнут лимит длины ответа.\n"
    return report
