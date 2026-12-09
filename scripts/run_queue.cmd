@echo off
REM Detached queue: wait for TS-CAN training, then PhysNet training, then break tests (E4/E5) for both.
cd /d C:\Users\sa\pulse_or_prior
set PY=C:\Users\sa\Bloom\backend\venv\Scripts\python.exe
set L=G:\PulseOrPrior_Data\logs
:waittscan
findstr /c:"TRAIN_tscan_ALL_DONE" %L%\train_tscan.log >nul 2>&1 || (timeout /t 60 /nobreak >nul & goto waittscan)
call scripts\run_train.cmd physnet
for %%M in (tscan physnet) do (
  %PY% scripts\08_run_break_tests.py --model %%M >> %L%\break_tests.log 2>&1
)
echo QUEUE_ALL_DONE >> %L%\break_tests.log
