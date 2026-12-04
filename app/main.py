import sys
from multiprocessing import freeze_support


def main() -> int:
    freeze_support()

    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication

    from app.main_window import MainWindow
    from app.ui.theme import APP_QSS

    application = QApplication(sys.argv)
    application.setStyle("Fusion")
    application.setApplicationName("知译")
    application.setOrganizationName("Zhiyi")
    application.setFont(QFont("Microsoft YaHei UI", 10))
    application.setStyleSheet(APP_QSS)
    window = MainWindow()
    window.show()
    return application.exec()


if __name__ == "__main__":
    sys.exit(main())
