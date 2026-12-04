from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize
from PySide6.QtCore import Qt
from PySide6.QtCore import QTimer
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QFrame
from PySide6.QtWidgets import QHBoxLayout
from PySide6.QtWidgets import QLabel
from PySide6.QtWidgets import QProgressBar
from PySide6.QtWidgets import QPushButton
from PySide6.QtWidgets import QSizePolicy
from PySide6.QtWidgets import QVBoxLayout
from PySide6.QtWidgets import QWidget

from app.ui.theme import ACCENT
from app.ui.theme import MUTED
from app.ui.theme import make_icon
from app.ui.theme import repolish


def action_button(
    text: str, style: str = "", *, accessible_name: str = ""
) -> QPushButton:
    button = QPushButton(text)
    if style:
        button.setObjectName(style)
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    if accessible_name:
        button.setAccessibleName(accessible_name)
    return button


class ElidedLabel(QLabel):
    """Keep long paths readable while exposing the full value to assistive tools."""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.set_full_text(text)

    def set_full_text(self, text: str) -> None:
        self._full_text = text
        self.setAccessibleName(text)
        self.setToolTip(text)
        self._apply_text()

    def _apply_text(self) -> None:
        elided = self.fontMetrics().elidedText(
            self._full_text, Qt.TextElideMode.ElideMiddle, max(self.width() - 4, 40)
        )
        if elided != self.text():
            self.setText(elided)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._apply_text()


class PageHeader(QWidget):
    def __init__(self, title: str) -> None:
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(16)
        title_label = QLabel(title)
        title_label.setObjectName("pageTitle")
        row.addWidget(title_label, 1)
        self.actions = QHBoxLayout()
        self.actions.setSpacing(8)
        row.addLayout(self.actions)


class DropZone(QPushButton):
    files_dropped = Signal(list)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("添加 PDF", parent)
        self.setObjectName("dropZone")
        self.setAcceptDrops(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleDescription("可拖入 PDF 文件")
        self.setIcon(make_icon("plus", ACCENT, 20))
        self.setIconSize(QSize(20, 20))
        self.setMinimumHeight(200)

    def _set_drag_active(self, active: bool) -> None:
        self.setProperty("dragActive", active)
        repolish(self)

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if self.isEnabled() and self.pdf_paths(event.mimeData()):
            event.acceptProposedAction()
            self._set_drag_active(True)
        else:
            event.ignore()

    def dragLeaveEvent(self, event) -> None:  # noqa: N802
        self._set_drag_active(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event) -> None:  # noqa: N802
        self._set_drag_active(False)
        paths = self.pdf_paths(event.mimeData())
        if self.isEnabled() and paths:
            event.acceptProposedAction()
            self.files_dropped.emit(paths)
        else:
            event.ignore()

    @staticmethod
    def pdf_paths(mime_data) -> list[str]:
        return [
            url.toLocalFile()
            for url in mime_data.urls()
            if url.isLocalFile() and url.toLocalFile().lower().endswith(".pdf")
        ]


def add_result_buttons(
    layout: QHBoxLayout, source: str, dual: str | None, mono: str | None, open_path
) -> None:
    for label, path in (("双语版", dual), ("中文版", mono)):
        if not path:
            continue
        button = action_button(
            label, "link", accessible_name=f"打开 {source} 的{label}"
        )
        button.clicked.connect(lambda _checked=False, result=path: open_path(result))
        layout.addWidget(button)


class QueueRow(QFrame):
    remove_requested = Signal(object)
    open_requested = Signal(str)

    def __init__(self, path: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.path = path
        self.setObjectName("queueRow")
        self._locked = False
        self._state = "waiting"

        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 8, 12, 8)
        outer.setSpacing(4)
        top = QHBoxLayout()
        top.setSpacing(10)

        icon = QLabel()
        icon.setPixmap(make_icon("files", MUTED, 19).pixmap(QSize(19, 19)))
        icon.setFixedSize(19, 19)
        self.name = ElidedLabel(path.name)
        self.name.setToolTip(str(path))
        self.name.setObjectName("rowTitle")
        self._status = QLabel()
        self._status.setObjectName("rowStatus")
        self._actions = QHBoxLayout()
        self._actions.setSpacing(2)

        self._remove = action_button(
            "", "iconButton", accessible_name=f"移除 {path.name}"
        )
        self._remove.setIcon(make_icon("close", MUTED, 14))
        self._remove.setIconSize(QSize(14, 14))
        self._remove.setFixedSize(34, 34)
        self._remove.setToolTip("移除文件")
        self._remove.clicked.connect(lambda: self.remove_requested.emit(self.path))

        top.addWidget(icon)
        top.addWidget(self.name, 1)
        top.addWidget(self._status)
        top.addLayout(self._actions)
        top.addWidget(self._remove)
        outer.addLayout(top)

        self._progress = QProgressBar()
        self._progress.setObjectName("rowProgress")
        self._progress.setAccessibleName(f"{path.name} 的翻译进度")
        self._progress.setTextVisible(False)
        outer.addWidget(self._progress)
        self.set_state("waiting")

    def set_state(self, state: str, percent: int = 0) -> None:
        changed = self._state != state
        self._state = state
        running = state == "running"
        self._progress.setVisible(running)
        labels = {
            "waiting": "等待翻译",
            "running": f"{percent}%",
            "done": "已完成",
            "partial": "待补译",
            "error": "翻译失败",
            "cancelled": "已取消",
        }
        self._status.setText(labels[state])
        self.name.setAccessibleDescription(labels[state])
        self._status.setVisible(state != "waiting")
        if changed:
            self._status.setProperty("error", state == "error")
            repolish(self._status)
        if running:
            self._progress.setValue(percent)
        self.set_locked(self._locked)

    def set_locked(self, locked: bool) -> None:
        self._locked = locked
        self._remove.setEnabled(not locked and self._state != "running")

    def clear_result(self) -> None:
        while self._actions.count():
            widget = self._actions.takeAt(0).widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()

    def add_result(self, dual: str | None, mono: str | None) -> None:
        self.clear_result()
        add_result_buttons(
            self._actions, self.path.name, dual, mono, self.open_requested.emit
        )
        if self._actions.count() and self._state != "partial":
            self._status.hide()


class Toast(QFrame):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("toast")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        row = QHBoxLayout(self)
        row.setContentsMargins(14, 9, 14, 9)
        row.setSpacing(8)
        self._icon = QLabel()
        self._icon.setFixedSize(16, 16)
        self._text = QLabel()
        self._text.setTextFormat(Qt.TextFormat.PlainText)
        self._text.setWordWrap(True)
        self._text.setObjectName("toastText")
        row.addWidget(self._icon)
        row.addWidget(self._text)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)
        self.hide()

    def show_message(self, text: str, kind: str = "info") -> None:
        icons = {"success": "check", "error": "alert", "info": "info"}
        colors = {"success": "#a5ebc2", "error": "#ffbdb3", "info": "#c2dcff"}
        icon = make_icon(icons.get(kind, "info"), colors.get(kind, "#c2dcff"), 16)
        self._icon.setPixmap(icon.pixmap(QSize(16, 16)))
        self._text.setText(text)
        self.reposition()
        self.show()
        self.raise_()
        self._timer.start(3600)

    def reposition(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        self._text.setMaximumWidth(max(100, min(520, parent.width() - 80)))
        self.adjustSize()
        self.move(
            max(16, (parent.width() - self.width()) // 2),
            max(16, parent.height() - self.height() - 24),
        )
