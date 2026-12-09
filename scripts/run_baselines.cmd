@echo off
REM Detached, resumable: per-frame features for 42 videos, then all baselines.
cd /d C:\Users\sa\pulse_or_prior
C:\Users\sa\Bloom\backend\venv\Scripts\python.exe scripts\09_baselines.py >> G:\PulseOrPrior_Data\logs\baselines.log 2>&1
echo BASELINES_EXIT %ERRORLEVEL% >> G:\PulseOrPrior_Data\logs\baselines.log
