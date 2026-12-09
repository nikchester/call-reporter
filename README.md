# call-reporter

Отчёт по записи рабочего созвона. На входе — MP4 (или другой видео- и аудиофайл), на выходе — отчёт в Markdown:
краткое содержание, темы, решения, задачи с ответственными и сроками, открытые вопросы.

```
meeting.mp4 ──ffmpeg──▶ audio.wav ──whisper (локально: видеокарта или CPU)──▶ transcript ──Claude──▶ report.md
```

- Речь распознаётся **локально**: через [whisper.cpp](https://github.com/ggml-org/whisper.cpp) на видеокарте
  (Vulkan: AMD, Intel, NVIDIA, в том числе встроенные) или через
  [faster-whisper](https://github.com/SYSTRAN/faster-whisper) на CPU. Видео и аудио никуда не отправляются.
- В Claude уходит только текст расшифровки.
- Расшифровка сохраняется. Если отчёт не получился, повторный запуск возьмёт готовую расшифровку
  и не будет распознавать заново.

## Результат

Рядом с видео появляется папка `<имя видео>_report/`:

| Файл | Что внутри |
|------|-----------|
| `report.md` | готовый отчёт |
| `transcript.txt` | расшифровка с метками времени `[ЧЧ:ММ:СС]` |
| `transcript.json` | то же с точными таймкодами (для повторной генерации отчёта) |

## Установка

Нужны [uv](https://docs.astral.sh/uv/) и FFmpeg (`winget install Gyan.FFmpeg`).

1. Установите зависимости:
   ```
   uv sync
   ```
2. Выберите, через что Claude пишет отчёт (флаг `--backend`):

| `--backend` | Как работает | Что нужно |
|-------------|--------------|-----------|
| `claude-code` (по умолчанию) | вызывает `claude -p` без инструментов и MCP-серверов; расход идёт в счёт вашей подписки Claude | установленный и авторизованный [Claude Code](https://claude.com/claude-code) |
| `api` | Claude API, оплата по токенам (~$0.1–0.4 за час созвона) | `ant auth login` (аккаунт Claude Console) или `ANTHROPIC_API_KEY` в `.env` |
| `prompt` | сохраняет `prompt.md`; вы вставляете его в чат claude.ai и сохраняете ответ как `report.md` | ничего |

Для `--backend api`: CLI `ant` ставится командой
`go install github.com/anthropics/anthropic-cli/v2/cmd/ant@latest`. Ключ API из `.env` программа
не передаёт в Claude Code, чтобы тот не переключился с подписки на оплату по токенам.

3. Необязательно, но ускоряет распознавание в 2,5 раза: соберите `whisper.cpp` для видеокарты.
   1. Установите Vulkan SDK: `winget install KhronosGroup.VulkanSDK`.
   2. В Visual Studio Installer добавьте в Visual Studio 2022: «MSVC x64/x86 build tools»,
      «Windows SDK», «C++ CMake tools».
   3. Откройте новый терминал и выполните `scripts\build-whisper-cpp.cmd`. Сборка займёт 10–20 минут.

   Программа сама найдёт `.whisper-cpp\bin\whisper-cli.exe` и при первом запуске скачает модели
   (~0.9 ГБ) в `.whisper-cpp\models`. Если `whisper.cpp` не сработает, программа перейдёт на faster-whisper.

## Использование

Самый простой способ на Windows: перетащите MP4 на `report.bat`.

Из терминала:

```
uv run call-report "C:\Записи\созвон 2026-12-09.mp4"
```

С контекстом — отчёт получается точнее (имена, термины, кто за что отвечает):

```
uv run call-report meeting.mp4 -c "Еженедельный синк команды бэкенда, проект Hyperweek" -p "Анна (PM), Олег, Игорь"
```

Несколько файлов сразу:

```
uv run call-report day1.mp4 day2.mp4 -o C:\Отчёты
```

### Полезные флаги

| Флаг | Что делает |
|------|-----------|
| `-b`, `--backend` | `claude-code` (по умолчанию), `api` или `prompt` |
| `-c`, `--context` | о чём встреча |
| `-p`, `--participants` | участники и роли |
| `--date` | дата для отчёта, если в файле она неверная |
| `--template FILE` | свой шаблон отчёта (см. `src/call_reporter/templates/report_template.md`) |
| `-e`, `--engine` | `auto` (по умолчанию), `whisper-cpp` (видеокарта) или `faster-whisper` (CPU) |
| `--whisper-model` | `small` — быстрее, `large-v3` — точнее; по умолчанию `large-v3-turbo` |
| `--beam-size` | 1 — быстрее, 5 — точнее; по умолчанию 1 для whisper.cpp и 5 для faster-whisper |
| `--device cpu` | не использовать видеокарту |
| `--language auto` | автоопределение языка речи (по умолчанию `ru`) |
| `--transcript-only` | только расшифровка, без Claude |
| `--retranscribe` | распознать заново, даже если расшифровка уже есть |
| `--model` | модель Claude; для `claude-code` по умолчанию берётся модель из настроек Claude Code |
| `--effort` | глубина анализа Claude: `low` … `max`; по умолчанию `high` |

Значения по умолчанию можно задать в `.env` (см. `.env.example`).

## Сколько это занимает и стоит

- **Распознавание.** Замер на ноутбуке с Ryzen 5 5500U (6 ядер, встроенная Radeon, 8 ГБ RAM),
  модель `large-v3-turbo`, русская речь:

  | Движок | Час записи |
  |--------|-----------|
  | faster-whisper, CPU, `beam 5` | ~48 мин |
  | faster-whisper, CPU, `beam 1` | ~43 мин |
  | whisper.cpp, встроенная Radeon (Vulkan), `beam 1` + VAD | **~19 мин** |

  На дискретной видеокарте whisper.cpp работает в разы быстрее.
- **Отчёт.** Час разговора — это ~15–30 тыс. токенов. Отчёт пишется за 0.5–3 минуты.
  Через `claude-code` он расходует лимиты подписки, через `api` стоит порядка $0.1–0.4
  на `claude-opus-5-5`.

## Ограничения

- Говорящие не размечаются (нет диаризации). Claude называет человека, только если это ясно из
  разговора — по обращению по имени или из `--participants`.
- Распознавание ошибается в именах и терминах. Claude исправляет очевидное и ставит `(?)` там,
  где не уверен. Перед рассылкой отчёт стоит проверить.
- Содержимое экрана (слайды, демонстрация) не анализируется — только звук.

## Лицензия

[MIT](LICENSE).

## Разработка

```
uv run pytest
```

Структура:

- `src/call_reporter/audio.py` — извлечение звука и метаданных через ffmpeg/ffprobe;
- `src/call_reporter/transcribe.py` — распознавание через faster-whisper, сохранение и загрузка расшифровки;
- `src/call_reporter/whispercpp.py` — распознавание через `whisper-cli` (whisper.cpp), скачивание моделей;
- `scripts/build-whisper-cpp.cmd` — сборка whisper.cpp с Vulkan;
- `src/call_reporter/report.py` — промпт, вызов Claude API и файл промпта для claude.ai;
- `src/call_reporter/claude_code.py` — вызов Claude Code (`claude -p`);
- `src/call_reporter/templates/report_template.md` — шаблон отчёта;
- `src/call_reporter/cli.py` — командная строка.
