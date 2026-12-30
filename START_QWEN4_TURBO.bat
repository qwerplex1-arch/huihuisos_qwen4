@echo off
chcp 65001 >nul
setlocal
title Qwen4 Turbo Engine (RX 7600 + R7 5700X)

echo [Qwen4 Turbo] Cleaning old processes on VRAM / port 8080...
taskkill /F /IM llama-server.exe >nul 2>&1
taskkill /F /IM strata-poly.exe >nul 2>&1
timeout /t 1 /nobreak >nul

set "HF_HOME=A:\qwen4-turbo\hf_cache"
set "PYTHONUNBUFFERED=1"
set "PYTHONIOENCODING=utf-8"
set "PATH=A:\PolyStrata\rocm\bin;A:\PolyStrata;%PATH%"

echo [Qwen4 Turbo] Web Studio:  http://127.0.0.1:8080
echo [Qwen4 Turbo] OpenAI API:  http://127.0.0.1:8080/v1
echo.
python "A:\qwen4-turbo\server.py"
pause
