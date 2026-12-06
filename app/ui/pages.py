from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize
from PySide6.QtCore import Qt
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QFormLayout
from PySide6.QtWidgets import QFrame
from PySide6.QtWidgets import QHBoxLayout
from PySide6.QtWidgets import QLabel
from PySide6.QtWidgets import QLineEdit
from PySide6.QtWidgets import QProgressBar
from PySide6.QtWidgets import QScrollArea
from PySide6.QtWidgets import QVBoxLayout
from PySide6.QtWidgets import QWidget

from app.services.settings_service import ApiSettings
from app.ui.theme import ACCENT
from app.ui.theme import MUTED
from app.ui.theme import make_icon
from app.ui.theme import repolish
from app.ui.widgets import DropZone
from app.ui.widgets import ElidedLabel
from app.ui.widgets import PageHeader
from app.ui.widgets import QueueRow
from app.ui.widgets import action_button
from app.ui.widgets import add_result_buttons


def _page_layout(page: QWidget) -> QVBoxLayout:
    layout = QVBoxLayout(page)
    layout.setContentsMargins(36, 30, 36, 26)
    layout.setSpacing(18)
    return layout


def _section(title: str) -> tuple[QFrame, QVBoxLayout]:
    panel = QFrame()
    panel.setObjectName("panel")
    panel.setAccessibleName(title)
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(18, 16, 18, 16)
    layout.setSpacing(10)
    label = QLabel(title)
    label.setObjectName("sectionTitle")
    layout.addWidget(label)
    return panel, layout


def _status_label() -> QLabel:
    label = QLabel()
    label.setObjectName("feedback")
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    label.hide()
    return label


def _set_feedback(label: QLabel, text: str, kind: str) -> None:
    if label.property("kind") != kind:
        label.setProperty("kind", kind)
        repolish(label)
    label.setText(text)
    label.setVisible(bool(text))


class HistoryPage(QWidget):
    add_requested = Signal()
    files_dropped = Signal(list)
    open_path = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAccessibleName("最近完成")
        outer = _page_layout(self)
        outer.addWidget(PageHeader("最近完成"))

        self.drop = DropZone()
        self.drop.setAccessibleIdentifier("history.add-files")
        self.drop.setMinimumHeight(248)
        self.drop.clicked.connect(self.add_requested)
        self.drop.files_dropped.connect(self.files_dropped)
        outer.addWidget(self.drop)

        self._recent = QFrame()
        self._recent.setObjectName("panel")
        self._recent_layout = QVBoxLayout(self._recent)
        self._recent_layout.setContentsMargins(16, 8, 12, 8)
        self._recent_layout.setSpacing(4)
        outer.addWidget(self._recent)
        self._recent.hide()
        outer.addStretch(1)

    def set_busy(self, busy: bool) -> None:
        self.drop.setEnabled(not busy)

    def set_recent(self, entries: list[dict]) -> None:
        while self._recent_layout.count():
            widget = self._recent_layout.takeAt(0).widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        self._recent.setVisible(bool(entries))
        self.drop.setVisible(not entries)
        for entry in entries[:6]:
            row = QWidget()
            layout = QHBoxLayout(row)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(10)
            icon = QLabel()
            icon.setPixmap(make_icon("files", MUTED, 17).pixmap(QSize(17, 17)))
            source = str(entry.get("source", ""))
            name = Path(source).name or "已完成的 PDF"
            label = ElidedLabel(name)
            label.setObjectName("rowTitle")
            label.setToolTip(
                "\n".join(filter(None, (source, str(entry.get("time", "")))))
            )
            layout.addWidget(icon)
            layout.addWidget(label, 1)
            add_result_buttons(
                layout, name, entry.get("dual"), entry.get("mono"), self.open_path.emit
            )
            self._recent_layout.addWidget(row)


class TranslatePage(QWidget):
    add_requested = Signal()
    files_dropped = Signal(list)
    start_requested = Signal()
    cancel_requested = Signal()
    clear_requested = Signal()
    remove_requested = Signal(object)
    output_change_requested = Signal()
    open_output_requested = Signal()
    diagnostics_requested = Signal(str)
    open_path = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAccessibleName("翻译队列")
        self._rows: dict[Path, QueueRow] = {}
        self._busy = False
        self._diagnostics_path = ""
        outer = _page_layout(self)

        header = PageHeader("翻译队列")
        self._clear_button = action_button("清空队列", "ghost")
        self._clear_button.clicked.connect(self.clear_requested)
        self._add_button = action_button("添加 PDF")
        self._add_button.setAccessibleIdentifier("translation.add-more-files")
        self._add_button.setIcon(make_icon("plus", ACCENT, 15))
        self._add_button.setIconSize(QSize(15, 15))
        self._add_button.clicked.connect(self.add_requested)
        header.actions.addWidget(self._clear_button)
        header.actions.addWidget(self._add_button)
        outer.addWidget(header)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        container = QWidget()
        self._list_layout = QVBoxLayout(container)
        self._list_layout.setContentsMargins(0, 0, 0, 0)
        self._list_layout.setSpacing(6)
        self._empty = DropZone()
        self._empty.setAccessibleIdentifier("translation.add-files")
        self._empty.clicked.connect(self.add_requested)
        self._empty.files_dropped.connect(self.files_dropped)
        self._list_layout.addWidget(self._empty)
        self._list_layout.addStretch(1)
        scroll.setWidget(container)
        outer.addWidget(scroll, 1)

        footer = QFrame()
        footer.setObjectName("taskFooter")
        actions = QVBoxLayout(footer)
        actions.setContentsMargins(0, 14, 0, 0)
        actions.setSpacing(8)

        feedback = QHBoxLayout()
        self._status = _status_label()
        self._percent = QLabel()
        self._percent.setObjectName("rowStatus")
        self._percent.hide()
        self._diagnostics = action_button("错误统计", "ghost")
        self._diagnostics.setAccessibleIdentifier("translation.diagnostics")
        self._diagnostics.clicked.connect(
            lambda: self.diagnostics_requested.emit(self._diagnostics_path)
        )
        self._diagnostics.hide()
        feedback.addWidget(self._status, 1)
        feedback.addWidget(self._diagnostics)
        feedback.addWidget(self._percent)
        actions.addLayout(feedback)

        self._overall = QProgressBar()
        self._overall.setAccessibleName("总翻译进度")
        self._overall.setTextVisible(False)
        self._overall.hide()
        actions.addWidget(self._overall)

        controls = QHBoxLayout()
        controls.setSpacing(6)
        folder = QLabel()
        folder.setPixmap(make_icon("folder", MUTED, 19).pixmap(QSize(19, 19)))
        folder.setFixedSize(19, 19)
        self._output_label = ElidedLabel()
        self._output_label.setObjectName("outputPath")
        self._change_output = action_button("更改输出目录", "ghost")
        self._change_output.clicked.connect(self.output_change_requested)
        self._open_output = action_button(
            "打开", "ghost", accessible_name="打开输出目录"
        )
        self._open_output.clicked.connect(self.open_output_requested)

        self._cancel_button = action_button("取消翻译", "ghost")
        self._cancel_button.setAccessibleIdentifier("translation.cancel")
        self._cancel_button.clicked.connect(self.cancel_requested)
        self._cancel_button.hide()
        self._start_button = action_button("开始翻译", "primary")
        self._start_button.setAccessibleIdentifier("translation.start")
        self._start_button.clicked.connect(self.start_requested)

        controls.addWidget(folder)
        controls.addWidget(self._output_label, 1)
        controls.addWidget(self._change_output)
        controls.addWidget(self._open_output)
        controls.addSpacing(10)
        controls.addWidget(self._cancel_button)
        controls.addWidget(self._start_button)
        actions.addLayout(controls)
        outer.addWidget(footer)
        self._update_actions()

    def set_api_state(self, configured: bool) -> None:
        self._start_button.setText("开始翻译" if configured else "配置接口")

    def set_files(self, paths: list[Path]) -> None:
        desired = set(paths)
        for path in list(self._rows):
            if path not in desired:
                row = self._rows.pop(path)
                self._list_layout.removeWidget(row)
                row.hide()
                row.deleteLater()
        for path in paths:
            if path in self._rows:
                continue
            row = QueueRow(path)
            row.remove_requested.connect(self.remove_requested)
            row.open_requested.connect(self.open_path)
            self._rows[path] = row
            self._list_layout.insertWidget(self._list_layout.count() - 1, row)
        self._empty.setVisible(not paths)
        if not self._busy:
            self.set_status("")
            self.set_percent("")
            self._overall.hide()
        self._update_actions()

    def update_file_state(self, path: Path, state: str, percent: int = 0) -> None:
        row = self._rows.get(path)
        if row is not None:
            row.set_state(state, percent)

    def add_result(self, path: Path, dual: str | None, mono: str | None) -> None:
        row = self._rows.get(path)
        if row is not None:
            row.add_result(dual, mono)

    def begin_run(self) -> None:
        for row in self._rows.values():
            row.clear_result()
            row.set_state("waiting")
        self.set_percent("")
        self.set_diagnostics_path("")
        self.set_progress_value(0)
        self._overall.setVisible(len(self._rows) > 1)

    def set_busy(self, busy: bool, *, can_cancel: bool = False) -> None:
        self._busy = busy
        self._cancel_button.setVisible(can_cancel)
        self._cancel_button.setEnabled(can_cancel)
        for row in self._rows.values():
            row.set_locked(busy)
        self._update_actions()

    def set_status(self, text: str, kind: str = "") -> None:
        _set_feedback(self._status, text, kind)

    def set_diagnostics_path(self, path: str) -> None:
        self._diagnostics_path = path
        self._diagnostics.setVisible(bool(path))

    def set_percent(self, text: str) -> None:
        self._percent.setText(text)
        self._percent.setVisible(bool(text) and len(self._rows) > 1)

    def set_progress_value(self, value: int) -> None:
        self._overall.setRange(0, 100)
        self._overall.setValue(max(0, min(100, value)))

    def set_progress_indeterminate(self, active: bool) -> None:
        self._overall.setRange(0, 0 if active else 100)
        self._overall.setVisible(active or (self._busy and len(self._rows) > 1))

    def set_output(self, directory: Path | str) -> None:
        self._output_label.set_full_text(str(directory))
        self._output_label.setAccessibleName(f"输出目录 {directory}")

    def _update_actions(self) -> None:
        has_files = bool(self._rows)
        self._start_button.setVisible(has_files and self._cancel_button.isHidden())
        self._start_button.setEnabled(has_files and not self._busy)
        for widget in (self._add_button, self._clear_button):
            widget.setVisible(has_files)
        for widget in (
            self._empty,
            self._add_button,
            self._clear_button,
            self._change_output,
            self._open_output,
        ):
            widget.setEnabled(not self._busy)


class SettingsPage(QWidget):
    save_requested = Signal()
    test_requested = Signal()
    output_change_requested = Signal()
    open_cache_requested = Signal()
    credentials_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAccessibleName("设置")
        outer = _page_layout(self)
        outer.addWidget(PageHeader("设置"))
        content = QWidget()
        content.setMaximumWidth(740)
        groups = QVBoxLayout(content)
        groups.setContentsMargins(0, 0, 0, 0)
        groups.setSpacing(12)
        outer.addWidget(content)
        outer.addStretch(1)

        api, api_layout = _section("翻译接口")
        form = QFormLayout()
        form.setLabelAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setHorizontalSpacing(24)
        form.setVerticalSpacing(8)

        self.base_url = QLineEdit()
        self.api_key = QLineEdit()
        self.api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key.setAccessibleDescription(
            "保存后以明文存于当前 Windows 用户的注册表。"
        )
        self.model = QLineEdit()
        for name, identifier, widget in (
            ("Base URL", "base-url", self.base_url),
            ("API Key", "api-key", self.api_key),
            ("模型", "model", self.model),
        ):
            widget.setAccessibleName(name)
            widget.setAccessibleIdentifier(f"settings.{identifier}")
            widget.textChanged.connect(self.credentials_changed)

        key_row = QWidget()
        key_layout = QHBoxLayout(key_row)
        key_layout.setContentsMargins(0, 0, 0, 0)
        key_layout.setSpacing(6)
        self._key_toggle = action_button(
            "显示", "ghost", accessible_name="显示 API Key"
        )
        self._key_toggle.clicked.connect(self._toggle_key)
        key_layout.addWidget(self.api_key, 1)
        key_layout.addWidget(self._key_toggle)
        key_label = QLabel("API Key")
        key_label.setBuddy(self.api_key)
        form.addRow("Base URL", self.base_url)
        form.addRow(key_label, key_row)
        form.addRow("模型", self.model)
        api_layout.addLayout(form)
        groups.addWidget(api)

        api_actions = QHBoxLayout()
        self._status = _status_label()
        self._test_button = action_button("测试连接")
        self._test_button.setAccessibleIdentifier("settings.test-connection")
        self._test_button.clicked.connect(self.test_requested)
        self._save_button = action_button("保存设置", "primary")
        self._save_button.setAccessibleIdentifier("settings.save")
        self._save_button.clicked.connect(self.save_requested)
        api_actions.addWidget(self._status, 1)
        api_actions.addStretch(1)
        api_actions.addWidget(self._test_button)
        api_actions.addWidget(self._save_button)
        groups.addLayout(api_actions)
        self.credentials_changed.connect(lambda: self.set_status(""))

        storage, storage_layout = _section("文件")
        output_row = QHBoxLayout()
        self.output_label = ElidedLabel()
        self.output_label.setObjectName("outputPath")
        self._change_output = action_button(
            "更改", "ghost", accessible_name="更改默认输出目录"
        )
        self._change_output.clicked.connect(self.output_change_requested)
        output_row.addWidget(QLabel("输出目录"))
        output_row.addWidget(self.output_label, 1)
        output_row.addWidget(self._change_output)
        storage_layout.addLayout(output_row)
        cache_button = action_button("打开缓存目录", "ghost")
        cache_button.clicked.connect(self.open_cache_requested)
        storage_layout.addWidget(cache_button, alignment=Qt.AlignmentFlag.AlignLeft)
        groups.addWidget(storage)

    def load(self, api: ApiSettings, output_directory: Path) -> None:
        self.base_url.setText(api.base_url)
        self.api_key.setText(api.api_key)
        self.model.setText(api.model)
        self.set_output(output_directory)

    def values(self) -> ApiSettings:
        return ApiSettings(
            base_url=self.base_url.text().strip(),
            api_key=self.api_key.text().strip(),
            model=self.model.text().strip(),
        )

    def focus_credentials(self) -> None:
        fields = (self.base_url, self.api_key, self.model)
        next(
            (field for field in fields if not field.text().strip()), self.base_url
        ).setFocus()

    def set_status(self, text: str, kind: str = "") -> None:
        _set_feedback(self._status, text, kind)

    def set_output(self, directory: Path | str) -> None:
        self.output_label.set_full_text(str(directory))

    def set_busy(self, busy: bool, *, testing: bool = False) -> None:
        self._test_button.setText("测试中…" if testing else "测试连接")
        self._test_button.setEnabled(not busy)
        self._save_button.setEnabled(not testing)
        self._change_output.setEnabled(not busy)
        if testing:
            self.set_status("")

    def _toggle_key(self) -> None:
        hidden = self.api_key.echoMode() == QLineEdit.EchoMode.Password
        self.api_key.setEchoMode(
            QLineEdit.EchoMode.Normal if hidden else QLineEdit.EchoMode.Password
        )
        action = "隐藏" if hidden else "显示"
        self._key_toggle.setText(action)
        self._key_toggle.setAccessibleName(f"{action} API Key")


class AboutPage(QWidget):
    open_url = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        from pdf2zh_next import __version__

        self.setAccessibleName("关于")
        outer = _page_layout(self)
        outer.addWidget(PageHeader("关于"))
        panel = QFrame()
        panel.setObjectName("panel")
        panel.setMaximumWidth(620)
        form = QFormLayout(panel)
        form.setContentsMargins(20, 14, 20, 14)
        form.setVerticalSpacing(12)
        form.setHorizontalSpacing(28)
        form.setLabelAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        for key, value in (
            ("版本", __version__),
            ("PDF 引擎", "BabelDOC 0.8.1"),
            ("开源许可", "GNU AGPL v3"),
            ("源码", "随发布包提供"),
        ):
            form.addRow(key, QLabel(value))
        outer.addWidget(panel)

        links = QHBoxLayout()
        links.setSpacing(8)
        for label, url in (
            (
                "PDFMathTranslate-next",
                "https://github.com/PDFMathTranslate-next/PDFMathTranslate-next",
            ),
            ("BabelDOC", "https://github.com/funstory-ai/BabelDOC"),
        ):
            button = action_button(label, "link")
            button.setIcon(make_icon("external", ACCENT, 13))
            button.setIconSize(QSize(13, 13))
            button.clicked.connect(
                lambda _checked=False, target=url: self.open_url.emit(target)
            )
            links.addWidget(button)
        links.addStretch(1)
        outer.addLayout(links)
        outer.addStretch(1)
