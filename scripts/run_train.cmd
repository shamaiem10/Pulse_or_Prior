@echo off
REM Detached: mirror caches to the fast drive, then train+test one model on E1, E2a, E2b (seed 100).
REM Usage: run_train.cmd tscan   |   run_train.cmd physnet
cd /d C:\Users\sa\pulse_or_prior
set PY=C:\Users\sa\Bloom\backend\venv\Scripts\python.exe
set L=G:\PulseOrPrior_Data\logs\train_%1.log
echo ---- start %DATE% %TIME% ---- >> %L%
%PY% scripts\05_make_filelists.py >> %L% 2>&1
for %%E in (E1 E2a E2b) do (
  %PY% scripts\06_train_eval.py --exp %%E --model %1 >> %L% 2>&1
)
echo TRAIN_%1_ALL_DONE >> %L%
