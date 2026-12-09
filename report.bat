@echo off
rem Drag one or more MP4 files onto this file to get a report next to each video.
chcp 65001 >nul
uv run --project "%~dp0" call-report %*
echo.
pause
