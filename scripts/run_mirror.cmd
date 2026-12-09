@echo off
REM Detached: mirror finished caches to the fast drive and refresh all file lists (resumable).
cd /d C:\Users\sa\pulse_or_prior
C:\Users\sa\Bloom\backend\venv\Scripts\python.exe scripts\05_make_filelists.py >> G:\PulseOrPrior_Data\logs\mirror.log 2>&1
echo MIRROR_EXIT %ERRORLEVEL% >> G:\PulseOrPrior_Data\logs\mirror.log
