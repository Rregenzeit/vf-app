"""VisionForge.exe 런처 — build_exe.bat 으로 빌드한다.

exe 안에 앱 소스와 창 아이콘(APP_FILES)을 넣어 두고, 실행할 때마다 exe 옆 폴더로 복사한 뒤
conda 'visionforge' 환경의 python 으로 main.py 를 띄운다. exe 하나만 옮기면
최신 소스가 같이 배포되는 구조다.

주의: .py 는 실행할 때마다 exe 에 든 버전으로 덮어쓴다. 소스를 고쳤으면 반드시
exe 를 다시 빌드할 것. visionforge.json 은 폴더에 없을 때만 복사한다(현장 설정 보존).
"""
import ctypes
import shutil
import subprocess
import sys
from pathlib import Path

CONDA_CANDIDATES = [
    Path.home() / 'anaconda3',
    Path.home() / 'miniconda3',
    Path('C:/ProgramData/anaconda3'),
    Path('C:/ProgramData/miniconda3'),
]

APP_FILES = [
    'main.py', 'main_window.py', 'canvas_widget.py', 'infer_worker.py',
    'utils.py', 'yolox_seg.py', 'sam_helper.py', 'visionforge.json', 'icon.png',
]

APP_DIR    = Path(sys.executable).parent if getattr(sys, 'frozen', False) else Path(__file__).parent
BUNDLE_DIR = Path(getattr(sys, '_MEIPASS', APP_DIR))
SCRIPT     = APP_DIR / 'main.py'


def sync_app_files():
    if not getattr(sys, 'frozen', False):
        return
    for name in APP_FILES:
        dst = APP_DIR / name
        if name == 'visionforge.json' and dst.exists():
            continue
        src = BUNDLE_DIR / name
        if not src.exists():
            continue
        shutil.copy2(src, dst)


def find_python():
    for base in CONDA_CANDIDATES:
        python = base / 'envs' / 'visionforge' / 'python.exe'
        if python.exists():
            return python

    venv_python = APP_DIR / 'venv' / 'Scripts' / 'python.exe'
    if venv_python.exists():
        return venv_python

    return None


def _error(msg: str):
    ctypes.windll.user32.MessageBoxW(0, msg, 'VisionForge', 0x10)


def main():
    python = find_python()
    if python is None:
        _error('VisionForge 실행 환경을 찾을 수 없습니다.\nsetup.bat을 먼저 실행해주세요.')
        sys.exit(1)

    sync_app_files()

    subprocess.Popen(
        [str(python), str(SCRIPT)],
        cwd=str(APP_DIR),
        creationflags=subprocess.CREATE_NO_WINDOW,
    )


if __name__ == '__main__':
    main()
