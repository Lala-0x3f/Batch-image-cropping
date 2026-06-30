@echo off
setlocal
cd /d "%~dp0"

echo [1/2] 正在检查环境...
if not exist ".venv\Scripts\python.exe" (
    echo [错误] 未找到虚拟环境 .venv。请确保在项目目录下运行。
    pause
    exit /b 1
)

echo [2/2] 正在启动一键抠图应用...
".venv\Scripts\python.exe" gradio_app.py

if %ERRORLEVEL% neq 0 (
    echo [错误] 应用启动失败。
    pause
)
pause
