import sys
from PyQt6.QtWidgets import QApplication
from main_window import MainWindow


def main():
    if sys.platform == 'win32':
        # pythonw.exe를 같이 쓰는 삼겹살 GUI와 작업 표시줄 그룹(아이콘)이 섞이지 않게 한다
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID('VisionForge.Studio')
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
