@echo off
REM Run from source (no exe). Finds the env in the same order as setup.bat.
cd /d %~dp0
SET PYW=
FOR %%B IN ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "C:\ProgramData\anaconda3" "C:\ProgramData\miniconda3") DO (
    IF NOT DEFINED PYW IF EXIST "%%~B\envs\visionforge\pythonw.exe" SET "PYW=%%~B\envs\visionforge\pythonw.exe"
)
IF NOT DEFINED PYW IF EXIST "venv\Scripts\pythonw.exe" SET "PYW=venv\Scripts\pythonw.exe"
IF NOT DEFINED PYW (
    echo [FAIL] VisionForge env not found. Run setup.bat first.
    pause
    exit /b 1
)
start "" "%PYW%" main.py
