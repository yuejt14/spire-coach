@echo off
rem Usage: start-training.cmd [run] [quiet]   quiet = fewer game copies in low-power mode, about half as fast
rem Trains until stop-training.cmd is run (or this window is closed). Continues where it stopped last time.
title Regent training
cd /d "%~dp0"
set RUN=%1
if "%RUN%"=="" set RUN=regent
set PLAY=--workers 12 --decisions 147456
if /i "%2"=="quiet" set PLAY=--workers 3 --quiet
lab\venv\Scripts\python.exe -u training\train.py %RUN% --minutes 0 %PLAY% --helpers
if not defined NOPAUSE pause