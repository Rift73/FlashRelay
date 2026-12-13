@echo off
rem Opens a command prompt in which flashrelay-convert works from any folder.
setlocal DisableDelayedExpansion
set "ACTIVATE=%~dp0venv\Scripts\activate.bat"
set "CMD=%~dp0venv\Scripts\flashrelay-convert.cmd"
if not exist "%ACTIVATE%" (
    echo flashrelay-convert is not installed yet: run "install venv.bat" first.
    pause
    exit /b 1
)
if not exist "%CMD%" (
    echo flashrelay-convert installation is incomplete: re-run "install venv.bat".
    pause
    exit /b 1
)
setlocal EnableDelayedExpansion
cmd /k call "!ACTIVATE!" ^&^& echo. ^&^& echo flashrelay-convert is ready. For example: ^&^& echo   flashrelay-convert model.safetensors --size 576x576 ^&^& echo   flashrelay-convert model.safetensors --min 256x256 --opt 576x576 --max 1280x720 ^&^& echo All options: flashrelay-convert -help ^&^& echo.
