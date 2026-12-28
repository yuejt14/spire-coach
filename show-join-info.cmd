@echo off
rem Shows the address and the key a new helper PC asks for.
cd /d "%~dp0"
lab\venv\Scripts\python.exe training\join_info.py
pause
