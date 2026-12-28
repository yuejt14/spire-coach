@echo off
rem Asks the training to finish its round, save and stop.
cd /d "%~dp0"
set RUN=%1
if "%RUN%"=="" set RUN=regent
if not exist "lab\runs\%RUN%" (echo There is no training named %RUN%.) else (type nul > "lab\runs\%RUN%\STOP" & echo Asked the training to save and stop.)
if not defined NOPAUSE pause