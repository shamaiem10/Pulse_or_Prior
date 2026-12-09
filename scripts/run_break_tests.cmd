@echo off
REM Detached: E4 (shuffled) and E5 (frozen) for both models, using the E1 checkpoints.
cd /d C:\Users\sa\pulse_or_prior
set PY=C:\Users\sa\Bloom\backend\venv\Scripts\python.exe
set BLOG=G:\PulseOrPrior_Data\logs\break_tests.log
for %%M in (tscan physnet) do (
  %PY% -u scripts\08_run_break_tests.py --model %%M >> %BLOG% 2>&1
)
echo QUEUE_ALL_DONE >> %BLOG%
