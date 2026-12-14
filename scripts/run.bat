@echo off
cd /d "%~dp0.."
if not exist build\attention.exe (echo ERROR: run scripts\build.bat first. & exit /b 1)
if not exist results mkdir results
build\attention.exe > results\benchmark.txt 2>&1
set RC=%ERRORLEVEL%
type results\benchmark.txt
exit /b %RC%
