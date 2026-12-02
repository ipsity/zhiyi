from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtCore import QTimer
from PySide6.QtCore import QUrl
from PySide6.QtCore import Slot
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QFileDialog
from PySide6.QtWidgets import QFormLayout
from PySide6.QtWidgets import QHBoxLayout
from PySide6.QtWidgets import QLabel
from PySide6.QtWidgets import QLineEdit
from PySide6.QtWidgets import QListWidget
from PySide6.QtWidgets import QListWidgetItem
from PySide6.QtWidgets import QMainWindow
from PySide6.QtWidgets import QMenu
from PySide6.QtWidgets import QProgressBar
from PySide6.QtWidgets import QPushButton
from PySide6.QtWidgets import QVBoxLayout
from PySide6.QtWidgets import QWidget

from app.services.settings_service import ApiSettings
from app.services.settings_service import SettingsService
from app.services.translation_service import TranslationService
from app.workers.translation_worker import ConnectionTestWorker
from app.workers.translation_worker import TranslationWorker


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self._settings = SettingsService()
        self._service = TranslationService()
        self._worker: TranslationWorker | ConnectionTestWorker | None = None
        self._close_pending = False
        self._completed_files = 0
        self.setWindowTitle("知译 · PDF 翻译")
        self.resize(800, 660)
        self.setMinimumSize(620, 510)

        content = QWidget()
        content.setObjectName("mainContent")
        self.setCentralWidget(content)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(12)

        title = QLabel("PDF 翻译")
        title.setObjectName("title")
        subtitle = QLabel("英文 → 简体中文 · 支持带可复制文本的 PDF")
        subtitle.setObjectName("secondary")
        layout.addWidget(title)
        layout.addWidget(subtitle)

        self.inputs = QWidget()
        inputs_layout = QVBoxLayout(self.inputs)
        inputs_layout.setContentsMargins(0, 8, 0, 0)
        inputs_layout.setSpacing(10)
        layout.addWidget(self.inputs, 1)

        file_row = QHBoxLayout()
        file_row.addWidget(QLabel("待翻译文件"))
        file_row.addStretch()
        self.remove_button = QPushButton("移除所选")
        self.remove_button.setEnabled(False)
        self.remove_button.clicked.connect(self._remove_files)
        file_row.addWidget(self.remove_button)
        add_button = QPushButton("添加 PDF…")
        add_button.clicked.connect(self._choose_files)
        file_row.addWidget(add_button)
        inputs_layout.addLayout(file_row)

        self.files = QListWidget()
        self.files.setAccessibleName("待翻译文件")
        self.files.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.files.itemSelectionChanged.connect(self._update_buttons)
        inputs_layout.addWidget(self.files, 1)

        output_row = QHBoxLayout()
        output_label = QLabel("输出目录")
        output_row.addWidget(output_label)
        self.output = QLineEdit(str(self._settings.load_output_directory()))
        output_label.setBuddy(self.output)
        output_row.addWidget(self.output, 1)
        browse_button = QPushButton("选择…")
        browse_button.clicked.connect(self._choose_output)
        output_row.addWidget(browse_button)
        inputs_layout.addLayout(output_row)

        api = self._settings.load_api_settings()
        self.api_toggle = QPushButton("API 设置")
        self.api_toggle.setCheckable(True)
        inputs_layout.addWidget(self.api_toggle, alignment=Qt.AlignmentFlag.AlignLeft)
        api_panel = QWidget()
        api_panel.setObjectName("apiPanel")
        form = QFormLayout(api_panel)
        form.setContentsMargins(14, 12, 14, 12)
        form.setVerticalSpacing(8)
        self.base_url = QLineEdit(api.base_url)
        self.base_url.setPlaceholderText("https://api.openai.com/v1")
        self.api_key = QLineEdit(api.api_key)
        self.api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.model = QLineEdit(api.model)
        form.addRow("Base URL", self.base_url)
        form.addRow("API Key", self.api_key)
        form.addRow("模型名称", self.model)
        api_actions = QHBoxLayout()
        api_actions.setSpacing(8)
        test_button = QPushButton("测试连接")
        test_button.clicked.connect(self._test_connection)
        api_actions.addWidget(test_button)
        save_button = QPushButton("保存配置")
        save_button.clicked.connect(self._save_api)
        api_actions.addWidget(save_button)
        api_actions.addStretch()
        form.addRow("", api_actions)
        self.api_toggle.toggled.connect(api_panel.setVisible)
        self.api_toggle.setChecked(not all((api.base_url, api.api_key, api.model)))
        api_panel.setVisible(self.api_toggle.isChecked())
        inputs_layout.addWidget(api_panel)

        self.status = QLabel("添加 PDF 后即可开始翻译。")
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        layout.addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.setAccessibleName("翻译进度")
        layout.addWidget(self.progress)

        actions = QHBoxLayout()
        directory_button = QPushButton("打开输出目录")
        directory_button.clicked.connect(self._open_output)
        actions.addWidget(directory_button)
        self.results_button = QPushButton("打开结果")
        self.results = QMenu(self.results_button)
        self.results_button.setMenu(self.results)
        self.results_button.setEnabled(False)
        actions.addWidget(self.results_button)
        actions.addStretch()
        self.cancel_button = QPushButton("取消翻译")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self._cancel)
        actions.addWidget(self.cancel_button)
        self.start_button = QPushButton("开始翻译")
        self.start_button.setObjectName("primary")
        self.start_button.clicked.connect(self._start)
        actions.addWidget(self.start_button)
        layout.addLayout(actions)
        self._update_buttons()

        content.setStyleSheet("""
            QWidget { color: #23343d; font-size: 14px; }
            #mainContent { background: #f6f8f9; }
            #title { font-size: 28px; font-weight: 650; }
            #secondary { color: #52646c; }
            #apiPanel { background: #edf2f4; border-radius: 9px; }
            QListWidget, QLineEdit, QPushButton {
                background: #ffffff; border: 1px solid #a9b9c1; border-radius: 6px;
            }
            QLineEdit { padding: 5px 9px; }
            QListWidget { padding: 4px; }
            QListWidget::item { padding: 7px; }
            QListWidget::item:selected { background: #d6e7eb; color: #17323b; }
            QPushButton { padding: 6px 12px; }
            QPushButton:hover, QPushButton:checked { background: #e5eef1; }
            QLineEdit:focus, QListWidget:focus, QPushButton:focus { border-color: #246981; }
            #primary { background: #225c6d; border-color: #225c6d; color: white; }
            #primary:hover, #primary:focus { background: #174553; }
            QPushButton:disabled, #primary:disabled {
                background: #e8edef; border-color: #d5dfe2; color: #596970;
            }
            QProgressBar { border: 1px solid #c5d0d5; border-radius: 5px; text-align: center; }
            QProgressBar::chunk { background: #83bdc9; border-radius: 4px; }
        """)

    @Slot()
    def _choose_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "添加 PDF", "", "PDF (*.pdf)")
        self.add_files(paths)

    def add_files(self, paths: list[str]) -> None:
        existing = {
            self.files.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(self.files.count())
        }
        for filename in paths:
            path = Path(filename).resolve()
            if path.suffix.lower() != ".pdf" or path in existing:
                continue
            item = QListWidgetItem(path.name)
            item.setData(Qt.ItemDataRole.UserRole, path)
            item.setToolTip(str(path))
            self.files.addItem(item)
            existing.add(path)
        self._update_buttons()

    @Slot()
    def _remove_files(self) -> None:
        for item in self.files.selectedItems():
            self.files.takeItem(self.files.row(item))
        self._update_buttons()

    @Slot()
    def _choose_output(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "选择输出目录", self.output.text()
        )
        if folder:
            self.output.setText(folder)
            try:
                self._settings.save_output_directory(Path(folder))
            except OSError as error:
                self.status.setText(str(error))

    def _output_path(self) -> Path:
        value = self.output.text().strip()
        if not value:
            raise ValueError("请选择输出目录。")
        return Path(value).expanduser().resolve()

    def _api_settings(self) -> ApiSettings:
        api = ApiSettings(
            self.base_url.text().strip(),
            self.api_key.text().strip(),
            self.model.text().strip(),
        )
        self._service.validate_api_settings(api)
        return api

    @Slot()
    def _save_api(self) -> None:
        try:
            self._settings.save_api_settings(self._api_settings())
        except (ValueError, OSError) as error:
            self.status.setText(str(error))
        else:
            self.status.setText("API 配置已保存。")

    @Slot()
    def _test_connection(self) -> None:
        try:
            api = self._api_settings()
        except ValueError as error:
            self.status.setText(str(error))
            return
        worker = ConnectionTestWorker(self._service, api)
        worker.succeeded.connect(self._connection_succeeded)
        worker.failed.connect(self._show_error)
        self.status.setText("正在测试连接…")
        self._start_worker(worker)

    @Slot(str)
    def _connection_succeeded(self, model: str) -> None:
        self.status.setText(f"连接成功 · {model}")

    @Slot()
    def _start(self) -> None:
        try:
            api = self._api_settings()
            directory = self._output_path()
            self._settings.save_output_directory(directory)
        except (ValueError, OSError) as error:
            self.status.setText(str(error))
            return

        paths = [
            self.files.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(self.files.count())
        ]
        self.results.clear()
        self.results_button.setEnabled(False)
        self._completed_files = 0
        self.progress.setRange(0, 0)
        self.status.setText("正在连接翻译服务…")
        worker = TranslationWorker(self._service, paths, directory, api)
        worker.event_received.connect(self._show_progress)
        worker.failed.connect(self._show_error)
        worker.completed.connect(self._show_completion)
        worker.cancelled.connect(self._show_cancelled)
        self._start_worker(worker)

    def _start_worker(self, worker: TranslationWorker | ConnectionTestWorker) -> None:
        self._worker = worker
        worker.finished.connect(self._worker_finished)
        worker.finished.connect(worker.deleteLater)
        self._update_buttons()
        worker.start()

    @Slot()
    def _update_buttons(self) -> None:
        busy = self._worker is not None
        self.inputs.setEnabled(not busy)
        self.start_button.setEnabled(not busy and self.files.count() > 0)
        self.remove_button.setEnabled(bool(self.files.selectedItems()))
        self.cancel_button.setEnabled(isinstance(self._worker, TranslationWorker))

    @Slot(dict)
    def _show_progress(self, event: dict) -> None:
        kind = event["type"]
        if kind == "preparing":
            self.status.setText("正在准备 PDF 引擎资源…")
            return
        if "source_file" not in event:
            return
        name = Path(event["source_file"]).name
        count = self.files.count()
        if kind == "finish":
            self._completed_files += 1
            self.progress.setValue(round(100 * self._completed_files / count))
            result = event["translate_result"]
            for label, path in (
                ("双语版", result.dual_pdf_path),
                ("中文版", result.mono_pdf_path),
            ):
                if path:
                    action = self.results.addAction(f"{name} · {label}")
                    action.triggered.connect(
                        lambda _checked=False, result_path=path: self._open_path(
                            result_path
                        )
                    )
            self.results_button.setEnabled(not self.results.isEmpty())
        elif kind == "file_start":
            self.progress.setRange(0, 100)
            self.progress.setValue(round(100 * self._completed_files / count))
            self.status.setText(
                f"正在处理 {self._completed_files + 1}/{count} · {name}"
            )
        elif "overall_progress" in event:
            value = (100 * self._completed_files + event["overall_progress"]) / count
            self.progress.setValue(max(self.progress.value(), min(100, round(value))))

    @Slot(str)
    def _show_error(self, message: str) -> None:
        self.progress.setRange(0, 100)
        self.status.setText(message)

    @Slot()
    def _show_completion(self) -> None:
        self.status.setText(f"翻译完成 · 已处理 {self._completed_files} 份 PDF")

    @Slot()
    def _show_cancelled(self) -> None:
        self.progress.setRange(0, 100)
        self.status.setText(f"已取消 · 已完成 {self._completed_files} 份 PDF")

    @Slot()
    def _worker_finished(self) -> None:
        self._worker = None
        self._update_buttons()
        if self._close_pending:
            QTimer.singleShot(0, self.close)

    @Slot()
    def _cancel(self) -> None:
        if isinstance(self._worker, TranslationWorker):
            self.cancel_button.setEnabled(False)
            self.status.setText("正在取消并清理翻译进程…")
            self._worker.cancel()

    @Slot()
    def _open_output(self) -> None:
        try:
            self._open_path(self._output_path())
        except ValueError as error:
            self.status.setText(str(error))

    def _open_path(self, path: Path) -> None:
        if not path.exists() or not QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(path))
        ):
            self.status.setText(f"无法打开 {path.name}。")

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._worker is None:
            super().closeEvent(event)
        else:
            self._close_pending = True
            self._cancel()
            event.ignore()
