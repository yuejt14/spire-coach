@echo off
rem For a PC with the whole project, while another computer does the learning: this PC plays along. Close this window to stop.
rem What to choose is in helper-settings.json (see the helper's README): main_pc, key, games, quiet.
title Helping the training
cd /d "%~dp0"
lab\venv\Scripts\python.exe -u training\helper.py
if not defined NOPAUSE pause
