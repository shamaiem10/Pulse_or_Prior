@echo off
REM Detached, resumable preprocessing of both models. Safe to re-run any time.
cd /d C:\Users\sa\pulse_or_prior
set PY=C:\Users\sa\Bloom\backend\venv\Scripts\python.exe
%PY% scripts\04_preprocess.py --model tscan   >> G:\PulseOrPrior_Data\logs\preprocess_tscan.log 2>&1
%PY% scripts\04_preprocess.py --model physnet >> G:\PulseOrPrior_Data\logs\preprocess_physnet.log 2>&1
echo ALL_DONE >> G:\PulseOrPrior_Data\logs\preprocess_tscan.log
