"""`call-report VIDEO.mp4` -> VIDEO_report/{report.md, transcript.txt, transcript.json}."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from . import __version__
from .audio import MediaError, extract_audio, probe
from .transcribe import (
    DEFAULT_WHISPER_MODEL,
    default_threads,
    format_ts,
    load_transcript,
    save_transcript,
    transcribe,
    transcript_text,
)
from .whispercpp import PROJECT_ROOT, WhisperCppError, find_whisper_cli


def _log(msg: str = "") -> None:
    print(msg, file=sys.stderr, flush=True)


def output_dir_for(video: Path, output: Path | None, many: bool) -> Path:
    if output is None:
        return video.parent / f"{video.stem}_report"
    # With several inputs, -o is a parent folder holding one sub-folder per video.
    return output / f"{video.stem}_report" if many else output


def _progress_printer(started: float):
    def show(done: float, total: float | None) -> None:
        elapsed = format_ts(time.monotonic() - started)
        if total:
            pct = min(100, int(done / total * 100))
            line = f"  распознано {format_ts(done)} из {format_ts(total)} ({pct}%) · прошло {elapsed}"
        else:
            line = f"  распознано {format_ts(done)} · прошло {elapsed}"
        print("\r" + line.ljust(70), end="", file=sys.stderr, flush=True)
    return show


def resolve_engine(requested: str) -> str:
    """auto: whisper.cpp (GPU via Vulkan) if whisper-cli is built/installed, else faster-whisper (CPU)."""
    if requested == "faster-whisper":
        return requested
    if find_whisper_cli():
        return "whisper-cpp"
    if requested == "whisper-cpp":
        raise MediaError("whisper-cli not found. Build it: scripts\\build-whisper-cpp.cmd "
                         "(or set CALL_REPORT_WHISPER_CLI to its path).")
    return "faster-whisper"


def _language(args: argparse.Namespace) -> str | None:
    return None if args.language == "auto" else args.language


def _transcribe_whisper_cpp(wav: Path, duration_str: str | None, args: argparse.Namespace, started: float):
    from . import whispercpp

    gpu = args.device != "cpu"
    _log(f"[1/2] Распознаю речь: whisper.cpp на {'видеокарте (Vulkan)' if gpu else 'CPU'}, "
         f"модель {whispercpp.ggml_model_name(args.whisper_model)}, длительность {duration_str or '?'}…")
    model, vad = whispercpp.ensure_models(args.whisper_model, log=_log)
    return whispercpp.transcribe(
        wav,
        cli=find_whisper_cli(),
        model=model,
        vad=vad,
        language=_language(args),
        beam_size=args.beam_size or 1,
        threads=default_threads(),
        gpu=gpu,
        on_progress=_progress_printer(started),
    )


def _transcribe_faster_whisper(wav: Path, duration_str: str | None, args: argparse.Namespace, started: float):
    _log(f"[1/2] Распознаю речь: faster-whisper на CPU, модель {args.whisper_model}, "
         f"длительность {duration_str or '?'}…")
    _log("      Первый запуск скачивает модель (~1.5 ГБ). На CPU час записи распознаётся ~45 минут.")
    return transcribe(
        wav,
        model_size=args.whisper_model,
        language=_language(args),
        beam_size=args.beam_size or 5,
        device=args.device,
        on_progress=_progress_printer(started),
    )


def process_video(video: Path, out_dir: Path, args: argparse.Namespace) -> Path:
    if not video.is_file():
        raise MediaError(f"File not found: {video}")

    _log(f"\n=== {video.name} ===")
    info = probe(video)
    created = info.created or datetime.fromtimestamp(video.stat().st_mtime)
    date_str = args.date or created.strftime("%d.%m.%Y %H:%M")
    duration_str = format_ts(info.duration) if info.duration else None

    json_path = out_dir / "transcript.json"
    if json_path.exists() and not args.retranscribe:
        _log(f"[1/2] Расшифровка уже есть, беру готовую: {json_path}")
        segments, _ = load_transcript(json_path)
    else:
        engine = resolve_engine(args.engine)
        started = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="call-report-") as tmp:
            wav = extract_audio(video, Path(tmp) / "audio.wav")
            if engine == "whisper-cpp":
                try:
                    segments, lang = _transcribe_whisper_cpp(wav, duration_str, args, started)
                except WhisperCppError as e:
                    if args.engine != "auto":
                        raise MediaError(str(e)) from e
                    _log(f"\n      whisper.cpp не сработал, перехожу на faster-whisper (CPU):\n{e}")
                    engine = "faster-whisper"
                    started = time.monotonic()
            if engine == "faster-whisper":
                segments, lang = _transcribe_faster_whisper(wav, duration_str, args, started)
        _log(f"\n      Готово за {format_ts(time.monotonic() - started)}, фрагментов: {len(segments)}")
        save_transcript(segments, out_dir, {
            "source_file": video.name,
            "duration": info.duration,
            "language": lang,
            "engine": engine,
            "whisper_model": args.whisper_model,
        })

    if not segments:
        raise MediaError(f"{video.name}: no speech recognised, nothing to report.")

    if args.transcript_only:
        _log(f"Расшифровка: {out_dir / 'transcript.txt'}")
        return out_dir / "transcript.txt"

    from .report import DEFAULT_CLAUDE_MODEL, CallMeta, build_prompt_file, generate_report, load_template

    meta = CallMeta(
        source_file=video.name,
        date=date_str,
        duration=duration_str,
        context=args.context,
        participants=args.participants,
        language=args.report_language,
    )
    transcript = transcript_text(segments)
    template = load_template(args.template)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.backend == "prompt":
        prompt_path = out_dir / "prompt.md"
        prompt_path.write_text(build_prompt_file(transcript, meta, template), encoding="utf-8")
        _log(f"[2/2] Промпт для claude.ai: {prompt_path}")
        _log("      Вставьте его содержимое в новый чат claude.ai (или приложите файл),")
        _log(f"      а ответ сохраните как {out_dir / 'report.md'}")
        return prompt_path

    if args.backend == "claude-code":
        from .claude_code import generate_report_claude_code

        _log(f"[2/2] Составляю отчёт через Claude Code (модель {args.model or 'по умолчанию'}, "
             f"effort {args.effort})…")

        def on_tick(elapsed: float) -> None:
            print(f"\r      Claude пишет отчёт… прошло {format_ts(elapsed)}", end="", file=sys.stderr, flush=True)

        report = generate_report_claude_code(
            transcript, meta, template=template, model=args.model, effort=args.effort,
            strip_env=args.dotenv_keys, on_tick=on_tick,
        )
    else:
        model = args.model or DEFAULT_CLAUDE_MODEL
        _log(f"[2/2] Составляю отчёт через Claude API (`{model}`, effort {args.effort})…")
        received = 0

        def on_text(chunk: str) -> None:
            nonlocal received
            received += len(chunk)
            print(f"\r      получено символов: {received}", end="", file=sys.stderr, flush=True)

        report = generate_report(transcript, meta, template=template, model=model,
                                 effort=args.effort, on_text=on_text)
    _log("")
    report_path = out_dir / "report.md"
    report_path.write_text(report + "\n", encoding="utf-8")
    _log(f"Отчёт: {report_path}")
    return report_path


def build_parser() -> argparse.ArgumentParser:
    env = os.environ.get
    p = argparse.ArgumentParser(
        prog="call-report",
        description="Отчёт по записи рабочего созвона: MP4 → расшифровка → отчёт в Markdown.",
    )
    p.add_argument("videos", nargs="*", type=Path, help="видео- или аудиофайлы созвонов (mp4, mkv, webm, m4a…)")
    p.add_argument("-o", "--output", type=Path,
                   help="папка для результата (по умолчанию <имя видео>_report рядом с видео)")
    p.add_argument("-c", "--context", help="о чём встреча: проект, цель — помогает точнее понять разговор")
    p.add_argument("-p", "--participants", help="участники, например \"Анна (PM), Олег (backend)\"")
    p.add_argument("--date", help="дата встречи для отчёта, если в файле она неверная")
    p.add_argument("--template", type=Path, help="свой шаблон отчёта (Markdown)")
    p.add_argument("--report-language", default="ru", help="язык отчёта (по умолчанию ru)")

    g = p.add_argument_group("распознавание речи")
    g.add_argument("--whisper-model", default=env("CALL_REPORT_WHISPER_MODEL", DEFAULT_WHISPER_MODEL),
                   help=f"модель faster-whisper: tiny, base, small, medium, large-v3, large-v3-turbo "
                        f"(по умолчанию {DEFAULT_WHISPER_MODEL})")
    g.add_argument("--language", default=env("CALL_REPORT_LANGUAGE", "ru"),
                   help="язык речи: ru, en… или auto (по умолчанию ru)")
    g.add_argument("-e", "--engine", default=env("CALL_REPORT_ENGINE", "auto"),
                   choices=["auto", "whisper-cpp", "faster-whisper"],
                   help="auto — whisper.cpp на видеокарте, если собран (scripts\\build-whisper-cpp.cmd), "
                        "иначе faster-whisper на CPU")
    g.add_argument("--beam-size", type=int, default=None,
                   help="1 — быстрее, 5 — точнее (по умолчанию: whisper.cpp — 1, faster-whisper — 5)")
    g.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                   help="cpu — не использовать видеокарту")
    g.add_argument("--retranscribe", action="store_true", help="распознать заново, даже если расшифровка уже есть")
    g.add_argument("--transcript-only", action="store_true", help="только расшифровка, без отчёта")

    c = p.add_argument_group("Claude")
    c.add_argument("-b", "--backend", default=env("CALL_REPORT_BACKEND", "claude-code"),
                   choices=["claude-code", "api", "prompt"],
                   help="claude-code — через Claude Code по вашей подписке (по умолчанию); "
                        "api — через Claude API по ключу; prompt — сохранить prompt.md для claude.ai")
    c.add_argument("--model", default=env("CALL_REPORT_CLAUDE_MODEL"),
                   help="модель Claude (по умолчанию: claude-code — модель из настроек Claude Code, "
                        "api — claude-opus-5-5)")
    c.add_argument("--effort", default=env("CALL_REPORT_EFFORT", "high"),
                   choices=["low", "medium", "high", "xhigh", "max"])

    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Cyrillic in a Windows console
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    # Windows without Developer Mode can't symlink; HF falls back to copies and warns every run.
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    env_before = set(os.environ)
    load_dotenv(PROJECT_ROOT / ".env")
    load_dotenv()  # .env in the current folder, if any

    args = build_parser().parse_args(argv)
    if not args.videos:  # e.g. report.bat double-clicked instead of a file dropped on it
        _log("Не указан файл созвона.\n"
             "Перетащите MP4 на report.bat или выполните: uv run call-report <файл.mp4>\n"
             "Все параметры: uv run call-report --help")
        return 2
    # Keys that came from .env only: hidden from Claude Code so a key meant for `--backend api`
    # doesn't silently switch Claude Code from the user's plan to per-token API billing.
    args.dotenv_keys = sorted(
        k for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN") if k in os.environ and k not in env_before
    )
    many = len(args.videos) > 1
    failed = 0
    for video in args.videos:
        try:
            process_video(video, output_dir_for(video, args.output, many), args)
        except MediaError as e:
            _log(f"\nОшибка: {e}")
            failed += 1
        except KeyboardInterrupt:
            _log("\nПрервано.")
            return 130
        except Exception as e:  # noqa: BLE001 - report every failure per file, keep going
            _log(f"\nОшибка: {_explain(e)}")
            failed += 1
    return 1 if failed else 0


def _explain(e: Exception) -> str:
    from .report import ReportError

    if isinstance(e, ReportError):
        return f"{e} Расшифровка сохранена, повторный запуск возьмёт её."
    try:
        import anthropic
    except ImportError:
        return str(e)
    no_credentials = isinstance(e, TypeError) and "authentication method" in str(e)
    if no_credentials or isinstance(e, anthropic.AuthenticationError):
        return ("Claude API: нет доступа. Выполните `ant auth login` или задайте ANTHROPIC_API_KEY в .env. "
                "Расшифровка сохранена, повторный запуск возьмёт её.")
    if isinstance(e, anthropic.PermissionDeniedError):
        return f"Claude API: недостаточно прав ({e.message})."
    if isinstance(e, anthropic.NotFoundError):
        return f"Claude API: модель не найдена ({e.message})."
    if isinstance(e, anthropic.RateLimitError):
        return "Claude API: превышен лимит запросов. Повторите позже — расшифровка сохранена."
    if isinstance(e, anthropic.BadRequestError):
        return f"Claude API: некорректный запрос ({e.message})."
    if isinstance(e, anthropic.APIStatusError):
        return f"Claude API: ошибка {e.status_code} ({e.message})."
    if isinstance(e, anthropic.APIConnectionError):
        return "Claude API: нет соединения. Проверьте интернет — расшифровка сохранена."
    if isinstance(e, anthropic.AnthropicError):
        return f"Claude API: {e}. Выполните `ant auth login` или задайте ANTHROPIC_API_KEY в .env."
    return f"{type(e).__name__}: {e}"


if __name__ == "__main__":
    sys.exit(main())
