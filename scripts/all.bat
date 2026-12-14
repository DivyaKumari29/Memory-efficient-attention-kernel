@echo off
cd /d "%~dp0.."
python -m pytest -q tests\test_attention.py || exit /b 1
call scripts\build.bat || exit /b 1
call scripts\run.bat || exit /b 1
python scripts\plot.py || exit /b 1
python -m tests.gpu_check || exit /b 1
for %%T in (16 32 64) do python -m benchmarks.bench --tile %%T || exit /b 1
python -m demo.gpt2_demo || exit /b 1
echo ALL STEPS FINISHED
