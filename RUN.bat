@echo off
cd /d "%~dp0src"
py main.py
if errorlevel 1 pause
