@echo off
cd /d "%~dp0.."
where cl >nul 2>nul || (echo ERROR: cl not found. Use the x64 Native Tools Command Prompt. & exit /b 1)
where nvcc >nul 2>nul || (echo ERROR: nvcc not found. Check the CUDA Toolkit install. & exit /b 1)
if not exist build mkdir build
nvcc -O3 -std=c++17 -arch=sm_120 kernels\attention.cu -o build\attention.exe || exit /b 1
echo BUILD OK
