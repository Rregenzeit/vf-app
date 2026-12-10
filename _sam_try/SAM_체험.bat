@echo off
cd /d %~dp0
SET PY=
FOR %%B IN ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "C:\ProgramData\anaconda3" "C:\ProgramData\miniconda3") DO (
    IF NOT DEFINED PY IF EXIST "%%~B\envs\visionforge\python.exe" SET "PY=%%~B\envs\visionforge\python.exe"
)
IF NOT DEFINED PY SET "PY=..\venv\Scripts\python.exe"
"%PY%" sam_try.py %*
