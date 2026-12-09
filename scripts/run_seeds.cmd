@echo off
REM Detached: extra seeds (101, 102) for both models on E1, E2a, E2b, then their break tests (E4, E5).
cd /d C:\Users\sa\pulse_or_prior
set PY=C:\Users\sa\Bloom\backend\venv\Scripts\python.exe
set SLOG=G:\PulseOrPrior_Data\logs\seeds.log
for %%S in (101 102) do (
  for %%M in (tscan physnet) do (
    for %%E in (E1 E2a E2b) do (
      %PY% -u scripts\06_train_eval.py --exp %%E --model %%M --seed %%S >> %SLOG% 2>&1
    )
    %PY% -u scripts\08_run_break_tests.py --model %%M --seed %%S >> %SLOG% 2>&1
  )
)
echo SEEDS_ALL_DONE >> %SLOG%
