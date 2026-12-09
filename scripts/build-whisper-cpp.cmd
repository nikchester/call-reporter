@echo off
rem Build whisper.cpp's whisper-cli with the Vulkan GPU backend into .whisper-cpp\bin.
rem Works with AMD, Intel and NVIDIA GPUs, integrated ones included.
rem
rem Needs:
rem   - Visual Studio 2022 (Community is fine) with MSVC, Windows SDK and "C++ CMake tools"
rem   - Vulkan SDK:  winget install KhronosGroup.VulkanSDK   (then open a NEW terminal)
rem   - git
rem
rem Keep this file ASCII-only (see report.bat).
setlocal
set "TAG=v1.9.6"
set "ROOT=%~dp0..\.whisper-cpp"
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
rem vcvars64.bat itself calls vswhere.exe
set "PATH=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer;%PATH%"

if not exist "%VSWHERE%" goto no_vs
for /f "usebackq delims=" %%i in (`vswhere.exe -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS=%%i"
if not defined VS goto no_vs
if not defined VULKAN_SDK goto no_vulkan

call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "PATH=%VULKAN_SDK%\Bin;%PATH%"
rem Full paths: another cmake on PATH (e.g. MSYS) misreads Windows paths.
set "CMAKE=%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
set "NINJA=%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
if not exist "%CMAKE%" goto no_vs

if not exist "%ROOT%\src" git clone --depth 1 --branch %TAG% https://github.com/ggml-org/whisper.cpp.git "%ROOT%\src" || exit /b 1
"%CMAKE%" -S "%ROOT%\src" -B "%ROOT%\build" -G Ninja -DCMAKE_MAKE_PROGRAM="%NINJA%" -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DWHISPER_BUILD_TESTS=OFF -DBUILD_SHARED_LIBS=OFF || exit /b 1
rem -j 4 keeps memory use moderate on 8 GB laptops
"%CMAKE%" --build "%ROOT%\build" --target whisper-cli -j 4 || exit /b 1
if not exist "%ROOT%\bin" mkdir "%ROOT%\bin"
copy /y "%ROOT%\build\bin\whisper-cli.exe" "%ROOT%\bin\" >nul || exit /b 1
echo.
echo OK: %ROOT%\bin\whisper-cli.exe
echo Models are downloaded on the first run of call-report.
exit /b 0

:no_vs
echo Visual Studio 2022 with C++ tools not found.
echo Open Visual Studio Installer and add: MSVC x64/x86 build tools, Windows SDK, C++ CMake tools.
exit /b 1

:no_vulkan
echo VULKAN_SDK is not set. Run: winget install KhronosGroup.VulkanSDK
echo Then open a new terminal and run this script again.
exit /b 1
