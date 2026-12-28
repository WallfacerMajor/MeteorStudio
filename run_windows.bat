@echo off
cd /d "%~dp0"
pythonw run_studio_qt.py %*
if errorlevel 1 python run_studio_qt.py %*
