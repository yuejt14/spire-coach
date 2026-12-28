@echo off
rem Trains until stop-training.cmd is run (or this window is closed). Continues where it stopped last time.
title Regent training
cd /d "%~dp0"
set RUN=%1
if "%RUN%"=="" set RUN=regent
lab\venv\Scripts\python.exe -u training\train.py %RUN% --minutes 0 --workers 3 --quiet --helpers
if not defined NOPAUSE pause