@echo off
rem Drag one or more video files onto this file to get a report next to each video.
rem Also works from the Explorer "Send to" menu: put a shortcut to this file into shell:sendto
rem
rem Keep this file ASCII-only: cmd re-reads a batch file by byte offset, and after
rem chcp 65001 any multi-byte character shifts those offsets and breaks parsing.
rem
rem cd instead of: uv run --project "%~dp0" -- %~dp0 ends with a backslash, and a
rem backslash before the closing quote escapes it, gluing all arguments into one path.
chcp 65001 >nul
cd /d "%~dp0"
uv run call-report %*
echo.
pause
