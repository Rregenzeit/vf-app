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

IF NOT EXIST "%PYTHON%" GOTO conda_new
echo Checking existing visionforge...
"%PYTHON%" -c "import PyQt6, cv2, numpy, torch, torchvision, ultralytics" >nul 2>&1
IF NOT ERRORLEVEL 1 (
    echo [OK] visionforge already installed.
    cmd /k
    exit /b 0
)
echo [INFO] Some packages are missing. Installing again...
GOTO conda_new_deps

:conda_new
echo [STEP 1] Creating conda environment...
"%CONDA_BASE%\Scripts\conda.exe" create -n visionforge python=3.11 -y
IF ERRORLEVEL 1 GOTO failed

:conda_new_deps
CALL :install_deps
IF ERRORLEVEL 1 GOTO failed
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

IF NOT EXIST "%PYTHON%" GOTO venv_new
echo Checking existing venv...
"%PYTHON%" -c "import PyQt6, cv2, numpy, torch, torchvision, ultralytics" >nul 2>&1
IF NOT ERRORLEVEL 1 (
    echo [OK] venv already installed.
    cmd /k
    exit /b 0
)
echo [INFO] Some packages are missing. Installing again...
GOTO venv_new_deps

:venv_new
echo [STEP 1] Creating virtual environment...
python -m venv venv
IF ERRORLEVEL 1 GOTO failed

:venv_new_deps
CALL :install_deps
IF ERRORLEVEL 1 GOTO failed

:done
echo.
echo ================================
echo Setup complete! Run VisionForge.exe or VisionForge_yolox.bat to start.
echo ================================
cmd /k
exit /b 0

:failed
echo.
echo ================================
echo [FAIL] Setup failed. See the error above.
echo Check the internet connection, then run setup.bat again.
echo ================================
pause
exit /b 1

:install_deps
echo [STEP 2] Installing base packages...
"%PYTHON%" -m pip install pyqt6 opencv-python numpy
IF ERRORLEVEL 1 exit /b 1

echo [STEP 3] Checking GPU...
nvidia-smi > nul 2>&1
IF ERRORLEVEL 1 (
    echo No GPU - CPU version...
    "%PYTHON%" -m pip install torch torchvision
) ELSE (
    echo GPU detected - CUDA version...
    "%PYTHON%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
)
IF ERRORLEVEL 1 exit /b 1

echo [STEP 4] Installing ultralytics...
"%PYTHON%" -m pip install ultralytics
IF ERRORLEVEL 1 exit /b 1
exit /b 0
