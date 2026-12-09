@echo off
REM Detached: make shuffled/frozen test videos, then preprocess them for both models. Resumable.
cd /d C:\Users\sa\pulse_or_prior
set PY=C:\Users\sa\Bloom\backend\venv\Scripts\python.exe
set L=G:\PulseOrPrior_Data\logs\perturbed.log
%PY% scripts\07_make_perturbed.py >> %L% 2>&1
for %%K in (shuffled frozen) do (
  %PY% scripts\04_preprocess.py --model tscan   --raw G:\PulseOrPrior_Data\perturbed\%%K --cache-name UBFC_tscan_72_c180_%%K   >> %L% 2>&1
  %PY% scripts\04_preprocess.py --model physnet --raw G:\PulseOrPrior_Data\perturbed\%%K --cache-name UBFC_physnet_72_c128_%%K >> %L% 2>&1
)
echo PERTURBED_ALL_DONE >> %L%
