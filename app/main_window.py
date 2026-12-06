from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import QSize
from PySide6.QtCore import Qt
from PySide6.QtCore import QTimer
from PySide6.QtCore import QUrl
from PySide6.QtCore import Slot
from PySide6.QtGui import QDesktopServices
from PySide6.QtGui import QKeySequence
from PySide6.QtGui import QShortcut
from PySide6.QtWidgets import QButtonGroup
from PySide6.QtWidgets import QFileDialog
from PySide6.QtWidgets import QFrame
from PySide6.QtWidgets import QHBoxLayout
from PySide6.QtWidgets import QMainWindow
from PySide6.QtWidgets import QMessageBox
from PySide6.QtWidgets import QPushButton
from PySide6.QtWidgets import QScrollArea
from PySide6.QtWidgets import QStackedWidget
from PySide6.QtWidgets import QVBoxLayout
from PySide6.QtWidgets import QWidget

from app.services.settings_service import SettingsService
from app.services.translation_service import TranslationService
from app.ui.diagnostics import format_error_counts
from app.ui.diagnostics import latest_error_text
from app.ui.pages import AboutPage
from app.ui.pages import HistoryPage
from app.ui.pages import SettingsPage
from app.ui.pages import TranslatePage
from app.ui.theme import make_stateful_icon
from app.ui.widgets import DropZone
from app.ui.widgets import Toast
from app.workers.translation_worker import ConnectionTestWorker
from app.workers.translation_worker import TranslationWorker


class MainWindow(QMainWindow):
    TRANSLATE_PAGE = 0
    HISTORY_PAGE = 1
    SETTINGS_PAGE = 2

    def __init__(self) -> None:
        super().__init__()
        self._settings = SettingsService()
        self._service = TranslationService()
        self._worker: TranslationWorker | ConnectionTestWorker | None = None
        self._close_pending = False
        self._files: list[Path] = []
        self._active_file: Path | None = None
        self._completed_files = 0
        self._output_dir = self._settings.load_output_directory()
        self._api = self._settings.load_api_settings()

        self.setWindowTitle("知译")
        self.resize(1060, 720)
        self.setMinimumSize(780, 560)
        self.setAcceptDrops(True)

        central = QWidget()
        central.setObjectName("contentArea")
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_sidebar())

        self.stack = QStackedWidget()
        self.translate_page = TranslatePage()
        self.history_page = HistoryPage()
        self.settings_page = SettingsPage()
        self.about_page = AboutPage()
        self.stack.addWidget(self.translate_page)
        self.stack.addWidget(self._scroll_page(self.history_page))
        self.stack.addWidget(self._scroll_page(self.settings_page))
        self.stack.addWidget(self._scroll_page(self.about_page))
        root.addWidget(self.stack, 1)
        self.setCentralWidget(central)

        self.toast = Toast(self)
        self._wire_pages()
        self._open_shortcut = QShortcut(QKeySequence.StandardKey.Open, self)
        self._open_shortcut.activated.connect(self._choose_files)
        self._load_state()
        self._switch_page(self.TRANSLATE_PAGE)

    # -- shell -----------------------------------------------------------
    def _build_sidebar(self) -> QWidget:
        sidebar = QWidget()
        sidebar.setObjectName("sidebar")
        sidebar.setAccessibleName("导航")
        sidebar.setFixedWidth(166)

        column = QVBoxLayout(sidebar)
        column.setContentsMargins(12, 26, 12, 18)
        column.setSpacing(5)

        self._nav_group = QButtonGroup(self)
        self._nav_group.setExclusive(True)
        self._nav_buttons: list[QPushButton] = []
        for index, (icon_name, text) in enumerate(
            (
                ("files", "翻译"),
                ("clock", "最近完成"),
                ("settings", "设置"),
                ("info", "关于"),
            )
        ):
            button = QPushButton(text)
            button.setObjectName("navButton")
            button.setAccessibleIdentifier(f"navigation.{icon_name}")
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setIcon(make_stateful_icon(icon_name))
            button.setIconSize(QSize(18, 18))
            self._nav_group.addButton(button, index)
            column.addWidget(button)
            self._nav_buttons.append(button)
        self._nav_group.idClicked.connect(self._switch_page)

        column.addStretch(1)

        return sidebar

    @staticmethod
    def _scroll_page(page: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(page)
        return scroll

    def _wire_pages(self) -> None:
        self.history_page.add_requested.connect(self._choose_files)
        self.history_page.files_dropped.connect(self.add_files)
        self.history_page.open_path.connect(self._open_path)

        self.translate_page.add_requested.connect(self._choose_files)
        self.translate_page.files_dropped.connect(self.add_files)
        self.translate_page.start_requested.connect(self._start)
        self.translate_page.cancel_requested.connect(self._cancel)
        self.translate_page.clear_requested.connect(self._clear_files)
        self.translate_page.remove_requested.connect(self._remove_file)
        self.translate_page.output_change_requested.connect(self._choose_output)
        self.translate_page.open_output_requested.connect(
            lambda: self._open_path(self._output_dir)
        )
        self.translate_page.open_path.connect(self._open_path)
        self.translate_page.diagnostics_requested.connect(self._show_diagnostics)

        self.settings_page.save_requested.connect(self._save_api)
        self.settings_page.test_requested.connect(self._test_connection)
        self.settings_page.output_change_requested.connect(self._choose_output)
        self.settings_page.open_cache_requested.connect(self._open_cache)
        self.settings_page.credentials_changed.connect(self._sync_api_state)

        self.about_page.open_url.connect(self._open_url)

    def _load_state(self) -> None:
        self.settings_page.load(self._api, self._output_dir)
        self.translate_page.set_output(self._output_dir)
        self._sync_api_state()

    def _sync_api_state(self) -> None:
        api = self.settings_page.values()
        self.translate_page.set_api_state(
            bool(api.base_url and api.api_key and api.model)
        )

    @Slot(int)
    def _switch_page(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        if 0 <= index < len(self._nav_buttons):
            self._nav_buttons[index].setChecked(True)
        if index == self.HISTORY_PAGE:
            self.history_page.set_recent(self._settings.load_recent_results())
        self.toast.reposition()

    # -- files -----------------------------------------------------------
    def _choose_files(self) -> None:
        if self._worker is not None:
            self.toast.show_message("请等待当前任务完成", "info")
            return
        start_dir = str(self._files[0].parent) if self._files else str(Path.home())
        paths, _ = QFileDialog.getOpenFileNames(
            self, "选择 PDF", start_dir, "PDF (*.pdf)"
        )
        if paths:
            self.add_files(paths)

    @Slot(list)
    def add_files(self, paths: list[str]) -> None:
        if self._worker is not None:
            self.toast.show_message("请等待当前任务完成", "info")
            return
        added = 0
        skipped = 0
        existing = set(self._files)
        for raw in paths:
            path = Path(raw).expanduser()
            try:
                path = path.resolve()
            except OSError:
                skipped += 1
                continue
            if path.suffix.lower() != ".pdf" or path in existing or not path.is_file():
                skipped += 1
                continue
            self._files.append(path)
            existing.add(path)
            added += 1
        if added:
            self.translate_page.set_files(self._files)
            self._switch_page(self.TRANSLATE_PAGE)
        elif skipped:
            self.toast.show_message("没有可加入的 PDF 文件", "info")

    @Slot(object)
    def _remove_file(self, path: Path) -> None:
        if self._worker is not None:
            return
        self._files = [item for item in self._files if item != path]
        self.translate_page.set_files(self._files)

    @Slot()
    def _clear_files(self) -> None:
        if self._worker is not None:
            return
        self._files.clear()
        self.translate_page.set_files([])

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if self._worker is not None:
            return
        if DropZone.pdf_paths(event.mimeData()):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:  # noqa: N802
        paths = DropZone.pdf_paths(event.mimeData())
        if paths:
            event.acceptProposedAction()
            self.add_files(paths)

    # -- settings --------------------------------------------------------
    @Slot()
    def _save_api(self, notify: bool = True) -> bool:
        try:
            api = self.settings_page.values()
            self._service.validate_api_settings(api)
            self._settings.save_api_settings(api)
        except (ValueError, OSError) as error:
            self.settings_page.set_status(str(error), "error")
            return False
        self._api = api
        self._sync_api_state()
        if notify:
            self.settings_page.set_status("设置已保存", "success")
            if self._worker is None:
                self._start_connection_test(api, reuse=True)
        return True

    @Slot()
    def _test_connection(self) -> None:
        if self._worker is not None:
            return
        try:
            api = self.settings_page.values()
            self._service.validate_api_settings(api)
        except ValueError as error:
            self.settings_page.set_status(str(error), "error")
            return
        self._start_connection_test(api)

    def _start_connection_test(self, api, *, reuse=False) -> None:
        worker = ConnectionTestWorker(self._service, api, reuse=reuse)
        worker.succeeded.connect(self._connection_ok)
        worker.failed.connect(self._connection_failed)
        self._start_worker(worker)

    @Slot(str)
    def _connection_ok(self, model: str) -> None:
        self.settings_page.set_status(f"连接成功 · {model}", "success")

    @Slot(str)
    def _connection_failed(self, message: str) -> None:
        self.settings_page.set_status(message, "error")

    @Slot()
    def _choose_output(self) -> None:
        if self._worker is not None:
            return
        folder = QFileDialog.getExistingDirectory(
            self, "选择输出目录", str(self._output_dir)
        )
        if folder:
            self._set_output(Path(folder))

    def _set_output(self, directory: Path) -> None:
        self._output_dir = directory
        self.translate_page.set_output(directory)
        self.settings_page.set_output(directory)
        try:
            self._settings.save_output_directory(directory)
        except OSError as error:
            self.toast.show_message(str(error), "error")

    # -- translation -----------------------------------------------------
    @Slot()
    def _start(self) -> None:
        if self._worker is not None:
            return
        if not self._files:
            self.toast.show_message("请先添加 PDF", "info")
            return
        if not self._save_api(notify=False):
            self._switch_page(self.SETTINGS_PAGE)
            self.settings_page.focus_credentials()
            return
        directory = self._output_dir
        try:
            directory.mkdir(parents=True, exist_ok=True)
            self._settings.save_output_directory(directory)
        except OSError as error:
            self.toast.show_message(str(error), "error")
            return

        self._completed_files = 0
        self._active_file = None
        self.translate_page.begin_run()
        self._pending_paragraphs = 0
        self.translate_page.set_progress_indeterminate(True)
        self.translate_page.set_status("正在连接翻译服务…")
        worker = TranslationWorker(
            self._service, list(self._files), directory, self._api
        )
        worker.event_received.connect(self._show_progress)
        worker.failed.connect(self._show_error)
        worker.completed.connect(self._show_completion)
        worker.cancelled.connect(self._show_cancelled)
        self._start_worker(worker)

    def _start_worker(self, worker: TranslationWorker | ConnectionTestWorker) -> None:
        self._worker = worker
        self.translate_page.set_busy(
            True, can_cancel=isinstance(worker, TranslationWorker)
        )
        self.history_page.set_busy(True)
        self.settings_page.set_busy(
            True, testing=isinstance(worker, ConnectionTestWorker)
        )
        self._open_shortcut.setEnabled(False)
        worker.finished.connect(self._worker_finished)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    @Slot()
    def _worker_finished(self) -> None:
        worker = self._worker
        self._worker = None
        self.translate_page.set_busy(False)
        self.history_page.set_busy(False)
        self.settings_page.set_busy(False)
        self._open_shortcut.setEnabled(True)
        if isinstance(worker, TranslationWorker):
            self.translate_page.set_progress_indeterminate(False)
        if self._close_pending:
            QTimer.singleShot(0, self.close)

    @Slot(dict)
    def _show_progress(self, event: dict) -> None:
        kind = event.get("type")
        if kind == "preparing":
            self.translate_page.set_status("正在准备 PDF 引擎资源…")
            return
        source = event.get("source_file")
        if not source:
            return
        path = Path(source)
        count = max(1, len(self._files))
        if kind == "file_start":
            self._active_file = path
            self._paragraph_progress = ""
            self.translate_page.set_diagnostics_path(event.get("stats_path", ""))
            self.translate_page.set_progress_indeterminate(False)
            self.translate_page.set_status(
                f"{self._completed_files + 1} / {count}" if count > 1 else ""
            )
            self.translate_page.update_file_state(path, "running", 0)
            return
        if kind == "request_activity":
            error = event.get("last_request_error")
            if self._paragraph_progress or error:
                idle = event.get("seconds_since_response")
                activity = (
                    f" · {idle} 秒未回包" if idle is not None and idle >= 10 else ""
                )
                status = (
                    f"请求中 {event['in_flight']} · 排队 {event['waiting']}{activity}"
                )
                if self._paragraph_progress:
                    status = f"{self._paragraph_progress} · {status}"
                if error:
                    status += f" · 最近异常：{latest_error_text(error)}"
                self.translate_page.set_status(status)
            return
        if kind in ("finish", "partial"):
            result = event.get("translate_result")
            dual = getattr(result, "dual_pdf_path", None)
            mono = getattr(result, "mono_pdf_path", None)
            if kind == "partial":
                self._pending_paragraphs += event["pending"]
                self.translate_page.update_file_state(path, "partial")
                self.translate_page.add_result(path, dual, mono)
                self._active_file = None
                return
            self._completed_files += 1
            self.translate_page.update_file_state(path, "done", 100)
            self.translate_page.add_result(path, dual, mono)
            value = round(100 * self._completed_files / count)
            self.translate_page.set_progress_value(value)
            self.translate_page.set_percent(f"{value}%")
            self._settings.add_recent_result(str(path), dual, mono)
            self._active_file = None
            return
        if "overall_progress" in event:
            if event.get("stage") == "Translate Paragraphs":
                self._paragraph_progress = (
                    f"已处理段落 {event['stage_current']}/{event['stage_total']}"
                )
                self.translate_page.set_status(self._paragraph_progress)
            percent = max(0, min(99, int(event["overall_progress"])))
            self.translate_page.update_file_state(path, "running", percent)
            overall = (self._completed_files * 100 + percent) / count
            self.translate_page.set_progress_value(round(overall))
            self.translate_page.set_percent(f"{round(overall)}%")

    @Slot(str)
    def _show_error(self, message: str) -> None:
        if self._active_file is not None:
            self.translate_page.update_file_state(self._active_file, "error", 0)
        self.translate_page.set_progress_indeterminate(False)
        self.translate_page.set_percent("")
        self._show_task_feedback(message, "error")

    @Slot()
    def _show_completion(self) -> None:
        if self._pending_paragraphs:
            self.translate_page.set_percent("")
            self._show_task_feedback(
                f"还有 {self._pending_paragraphs} 段待补译。再次开始可继续。"
            )
            return
        self.translate_page.set_progress_value(100)
        self.translate_page.set_percent("")
        self._show_task_feedback(f"已翻译 {self._completed_files} 份 PDF", "success")
        if self.stack.currentIndex() == self.HISTORY_PAGE:
            self.history_page.set_recent(self._settings.load_recent_results())

    @Slot()
    def _show_cancelled(self) -> None:
        if self._active_file is not None:
            self.translate_page.update_file_state(self._active_file, "cancelled", 0)
            self._active_file = None
        self.translate_page.set_percent("")
        self._show_task_feedback(f"已取消，已完成 {self._completed_files} 份 PDF")

    def _show_task_feedback(self, text: str, kind: str = "info") -> None:
        self.translate_page.set_status(text, kind)
        if self.stack.currentIndex() != self.TRANSLATE_PAGE:
            self.toast.show_message(text, kind)

    @Slot(str)
    def _show_diagnostics(self, path: str) -> None:
        try:
            report = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.toast.show_message("暂时无法读取错误统计。", "error")
            return
        dialog = QMessageBox(self)
        dialog.setWindowTitle("错误统计")
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        dialog.setText(format_error_counts(report))
        open_report = dialog.addButton("打开 JSON", QMessageBox.ButtonRole.ActionRole)
        dialog.addButton(QMessageBox.StandardButton.Close)
        dialog.exec()
        if dialog.clickedButton() is open_report:
            self._open_path(path)

    @Slot()
    def _cancel(self) -> None:
        if isinstance(self._worker, TranslationWorker):
            self.translate_page.set_status("正在取消…")
            self._worker.cancel()

    # -- open ------------------------------------------------------------
    @Slot(str)
    def _open_path(self, path: str | Path) -> None:
        target = Path(path)
        if not target.exists() or not QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(target))
        ):
            self.toast.show_message(f"无法打开 {target.name or target}", "error")

    @Slot()
    def _open_cache(self) -> None:
        self._open_path(Path.home() / ".cache" / "pdf2zh_next")

    @Slot(str)
    def _open_url(self, url: str) -> None:
        if not QDesktopServices.openUrl(QUrl(url)):
            self.toast.show_message("无法打开链接", "error")

    # -- window ----------------------------------------------------------
    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.toast.reposition()

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._worker is None:
            super().closeEvent(event)
            return
        answer = QMessageBox.question(
            self,
            "退出知译",
            "翻译仍在进行，退出会停止当前任务。确定退出？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self._close_pending = True
            if isinstance(self._worker, TranslationWorker):
                self._worker.cancel()
            self.translate_page.set_status("正在退出…")
        event.ignore()
