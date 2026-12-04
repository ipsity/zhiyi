from __future__ import annotations

from PySide6.QtCore import QByteArray
from PySide6.QtCore import QRectF
from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon
from PySide6.QtGui import QPainter
from PySide6.QtGui import QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QWidget

MUTED = "#566172"
ACCENT = "#075cc5"

_ICON_BODIES = {
    "clock": ('<circle cx="12" cy="12" r="8.5"/><path d="M12 7.5V12l3 1.8"/>'),
    "files": (
        '<path d="M14 3H7a1 1 0 0 0-1 1v16a1 1 0 0 0 1 1h10a1 1 0 0 0 1-1V7z"/>'
        '<path d="M14 3v4h4"/>'
        '<path d="M9.5 12h5"/>'
        '<path d="M9.5 15.5h5"/>'
    ),
    "settings": (
        '<path d="M4 7h8"/><path d="M18 7h2"/>'
        '<path d="M4 17h2"/><path d="M12 17h8"/>'
        '<circle cx="15" cy="7" r="2.2"/>'
        '<circle cx="9" cy="17" r="2.2"/>'
    ),
    "info": (
        '<circle cx="12" cy="12" r="8.5"/><path d="M12 11v5"/><path d="M12 7.8h.01"/>'
    ),
    "folder": (
        '<path d="M3.5 7.5v10a1 1 0 0 0 1 1h15a1 1 0 0 0 1-1v-8'
        'a1 1 0 0 0-1-1H12l-2-2H4.5a1 1 0 0 0-1 1z"/>'
    ),
    "plus": '<path d="M12 5v14"/><path d="M5 12h14"/>',
    "close": '<path d="m6 6 12 12"/><path d="M18 6 6 18"/>',
    "check": '<path d="m5 12.5 4.6 4.5L19 6.5"/>',
    "alert": (
        '<path d="M12 4 2.9 20h18.2z"/><path d="M12 9.2v4.6"/><path d="M12 17.4h.01"/>'
    ),
    "external": (
        '<path d="M14 4h6v6"/><path d="m20 4-9.5 9.5"/>'
        '<path d="M18 13v6a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h6"/>'
    ),
}


def _render_pixmap(name: str, color: str, size: int) -> QPixmap:
    body = _ICON_BODIES[name].replace("{color}", color)
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" '
        f'fill="none" stroke="{color}" stroke-width="1.7" '
        'stroke-linecap="round" stroke-linejoin="round">'
        f"{body}</svg>"
    )
    renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    scale = 2
    pixmap = QPixmap(size * scale, size * scale)
    pixmap.setDevicePixelRatio(scale)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    renderer.render(painter, QRectF(0, 0, size, size))
    painter.end()
    return pixmap


def make_icon(name: str, color: str = MUTED, size: int = 18) -> QIcon:
    return QIcon(_render_pixmap(name, color, size))


def make_stateful_icon(
    name: str,
    color: str = MUTED,
    active_color: str = ACCENT,
    size: int = 18,
) -> QIcon:
    icon = QIcon()
    icon.addPixmap(
        _render_pixmap(name, color, size),
        QIcon.Mode.Normal,
        QIcon.State.Off,
    )
    icon.addPixmap(
        _render_pixmap(name, active_color, size),
        QIcon.Mode.Normal,
        QIcon.State.On,
    )
    icon.addPixmap(
        _render_pixmap(name, active_color, size),
        QIcon.Mode.Active,
        QIcon.State.On,
    )
    return icon


def repolish(widget: QWidget) -> None:
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()


APP_QSS = f"""
QWidget {{
    font-family: "Segoe UI", "Microsoft YaHei UI";
    font-size: 14px;
    color: #20252d;
}}
QMainWindow, QWidget#contentArea {{ background: #f8f9fb; }}
QScrollArea, QScrollArea > QWidget {{ border: none; background: transparent; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}

QWidget#sidebar {{ background: #edf0f4; border-right: 1px solid #dde2ea; }}
QPushButton#navButton {{
    color: {MUTED};
    background: transparent;
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 9px 11px;
    text-align: left;
    font-weight: 600;
}}
QPushButton#navButton:hover {{ color: #20252d; background: #e4e9ef; }}
QPushButton#navButton:pressed {{ background: #d4deea; }}
QPushButton#navButton:checked {{ color: {ACCENT}; background: #dfeafb; }}
QPushButton#navButton:focus {{ border-color: {ACCENT}; }}

QLabel#pageTitle {{ font-size: 25px; font-weight: 700; }}
QLabel#sectionTitle {{ font-size: 15px; font-weight: 650; }}
QLabel#rowTitle {{ font-weight: 600; }}
QLabel#outputPath, QLabel#rowStatus, QLabel#feedback {{ color: {MUTED}; font-size: 13px; }}
QLabel#rowStatus[error="true"], QLabel#feedback[kind="error"] {{ color: #9c3026; }}
QLabel#feedback[kind="success"] {{ color: #246447; }}

QFrame#panel, QFrame#queueRow {{
    background: #ffffff;
    border: 1px solid #e0e4ea;
    border-radius: 11px;
}}
QFrame#taskFooter {{ border-top: 1px solid #dce2ea; }}

QPushButton {{
    background: #ffffff;
    border: 1px solid #d1d8e2;
    border-radius: 8px;
    padding: 8px 14px;
    color: #242c36;
}}
QPushButton:hover {{ background: #eef3f9; border-color: #bac7d8; }}
QPushButton:pressed {{ background: #e3ebf5; }}
QPushButton:focus {{ border-color: {ACCENT}; }}
QPushButton:disabled {{
    color: #6d7684;
    background: #eef1f5;
    border-color: #e0e4eb;
}}
QPushButton#primary {{
    background: {ACCENT};
    border: 1px solid {ACCENT};
    color: #ffffff;
    font-weight: 600;
    padding: 8px 17px;
}}
QPushButton#primary:hover {{ background: #084ba7; border-color: #084ba7; }}
QPushButton#primary:focus {{ border-color: #003b83; }}
QPushButton#primary:disabled {{
    background: #e5ebf4;
    border-color: #e5ebf4;
    color: #6d7684;
}}
QPushButton#ghost, QPushButton#link, QPushButton#iconButton {{
    background: transparent;
    border: 1px solid transparent;
    color: {MUTED};
    padding: 7px 10px;
}}
QPushButton#link {{ color: {ACCENT}; }}
QPushButton#iconButton {{ padding: 4px; }}
QPushButton#ghost:hover, QPushButton#link:hover, QPushButton#iconButton:hover {{
    background: #e8eff9;
    color: {ACCENT};
}}
QPushButton#ghost:pressed, QPushButton#link:pressed, QPushButton#iconButton:pressed {{
    background: #dce8f8;
}}
QPushButton#ghost:focus, QPushButton#link:focus, QPushButton#iconButton:focus {{
    border-color: {ACCENT};
}}
QPushButton#ghost:disabled, QPushButton#link:disabled, QPushButton#iconButton:disabled {{
    background: transparent;
    color: #6d7684;
}}
QPushButton#dropZone {{
    background: #ffffff;
    color: {ACCENT};
    border: 1px dashed #a9b9ce;
    border-radius: 15px;
    font-size: 17px;
    font-weight: 600;
}}
QPushButton#dropZone:hover, QPushButton#dropZone:focus, QPushButton#dropZone[dragActive="true"] {{
    background: #edf4ff;
    border-color: {ACCENT};
}}
QPushButton#dropZone:pressed {{ background: #dfeafc; }}
QPushButton#dropZone:disabled {{ color: #6d7684; background: #f2f4f7; }}

QLineEdit {{
    background: #f7f8fb;
    border: 1px solid #d5dce6;
    border-radius: 7px;
    padding: 6px 10px;
    selection-background-color: #c8dcfb;
    selection-color: #20252d;
}}
QLineEdit:focus {{ background: #ffffff; border-color: {ACCENT}; }}

QProgressBar {{
    background: #e1e6ef;
    border: none;
    border-radius: 3px;
    min-height: 6px;
    max-height: 6px;
}}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}
QProgressBar#rowProgress {{ min-height: 4px; max-height: 4px; }}
QProgressBar#rowProgress::chunk {{ border-radius: 2px; }}

QFrame#toast {{ background: #283341; border-radius: 10px; }}
QLabel#toastText {{ color: #ffffff; font-size: 13px; }}

QScrollBar:vertical {{ background: transparent; width: 9px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: #b8c2d0; border-radius: 4px; min-height: 28px; }}
QScrollBar::handle:vertical:hover {{ background: #95a4b7; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
"""
