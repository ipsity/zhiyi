import sys
from multiprocessing import freeze_support


def main() -> int:
    freeze_support()

    from PySide6.QtWidgets import QApplication

    from app.main_window import MainWindow

    application = QApplication(sys.argv)
    application.setApplicationName("知译")
    window = MainWindow()
    window.show()
    return application.exec()


if __name__ == "__main__":
    sys.exit(main())
