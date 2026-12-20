@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set GRADIO_ANALYTICS_ENABLED=False
py app.py
