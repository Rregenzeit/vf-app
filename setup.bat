@echo off
cd /d %~dp0

SET CONDA_BASE=
IF EXIST "%USERPROFILE%\anaconda3\condabin\conda.bat" SET CONDA_BASE=%USERPROFILE%\anaconda3
IF EXIST "%USERPROFILE%\miniconda3\condabin\conda.bat" SET CONDA_BASE=%USERPROFILE%\miniconda3
IF EXIST "C:\ProgramData\anaconda3\condabin\conda.bat" SET CONDA_BASE=C:\ProgramData\anaconda3
IF EXIST "C:\ProgramData\miniconda3\condabin\conda.bat" SET CONDA_BASE=C:\ProgramData\miniconda3

IF NOT DEFINED CONDA_BASE GOTO use_venv

echo [OK] Conda: %CONDA_BASE%
SET PYTHON=%CONDA_BASE%\envs\visionforge\python.exe
SET PIP=%CONDA_BASE%\envs\visionforge\Scripts\pip.exe

IF EXIST "%PYTHON%" (
    echo [OK] visionforge already installed.
    cmd /k
    exit /b 0
)

echo [STEP 1] Creating conda environment...
%CONDA_BASE%\Scripts\conda.exe create -n visionforge python=3.11 -y

CALL :install_deps "%PIP%"
GOTO done

:use_venv
echo [INFO] Conda not found. Falling back to venv.

where python >nul 2>&1
IF ERRORLEVEL 1 (
    echo [FAIL] Python not found. Install Anaconda/Miniconda, or Python 3.11+ from python.org ^(check "Add to PATH"^), then rerun setup.bat.
    pause
    exit /b 1
)

SET PYTHON=venv\Scripts\python.exe
SET PIP=venv\Scripts\pip.exe

IF EXIST "%PYTHON%" (
    echo [OK] venv already installed.
    cmd /k
    exit /b 0
)

echo [STEP 1] Creating virtual environment...
python -m venv venv

CALL :install_deps "%PIP%"

:done
echo.
echo ================================
echo Setup complete! Run VisionForge.exe to start.
echo ================================
cmd /k
exit /b 0

:install_deps
echo [STEP 2] Installing base packages...
%~1 install pyqt6 opencv-python numpy

echo [STEP 3] Checking GPU...
nvidia-smi > nul 2>&1
IF ERRORLEVEL 1 (
    echo No GPU - CPU version...
    %~1 install torch torchvision
) ELSE (
    echo GPU detected - CUDA version...
    %~1 install torch torchvision --index-url https://download.pytorch.org/whl/cu121
)

echo [STEP 4] Installing ultralytics...
%~1 install ultralytics
goto :eof
