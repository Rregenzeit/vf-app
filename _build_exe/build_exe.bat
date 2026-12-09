@echo off
REM Build VisionForge.exe (launcher + bundled app sources from the parent folder).
REM Requires conda env "vf_build" (python 3.13 + pyinstaller):
REM   conda create -n vf_build python=3.13 -y
REM   %USERPROFILE%\anaconda3\envs\vf_build\python.exe -m pip install pyinstaller
REM Output: _build_exe\dist\VisionForge.exe  (copy it next to main.py)
cd /d %~dp0
SET ENV=%USERPROFILE%\anaconda3\envs\vf_build
SET PY=%ENV%\python.exe
SET SRC=%~dp0..
REM Without conda activate, Library\bin is not on PATH and PyInstaller misses
REM ffi/libbz2/liblzma/libcrypto/libmpdec DLLs (exe then fails: "DLL load failed ... _ctypes").
SET PATH=%ENV%;%ENV%\Library\bin;%PATH%

"%PY%" -m PyInstaller --noconfirm --clean --onefile --windowed ^
    --name VisionForge ^
    --icon "%SRC%\icon.ico" ^
    --distpath "%~dp0dist" --workpath "%~dp0work" --specpath "%~dp0work" ^
    --add-data "%SRC%\main.py;." ^
    --add-data "%SRC%\main_window.py;." ^
    --add-data "%SRC%\canvas_widget.py;." ^
    --add-data "%SRC%\infer_worker.py;." ^
    --add-data "%SRC%\utils.py;." ^
    --add-data "%SRC%\yolox_seg.py;." ^
    --add-data "%SRC%\sam_helper.py;." ^
    --add-data "%SRC%\visionforge.json;." ^
    --add-data "%SRC%\icon.png;." ^
    launcher.py
IF ERRORLEVEL 1 (
    echo [FAIL] build failed
    exit /b 1
)
echo [OK] %~dp0dist\VisionForge.exe
