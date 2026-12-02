from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from pathlib import Path

from PySide6.QtCore import QSettings


@dataclass(frozen=True)
class ApiSettings:
    base_url: str
    api_key: str = field(repr=False)
    model: str


class SettingsService:
    """Persist desktop preferences in the current user's Windows profile."""

    def __init__(self) -> None:
        self._settings = QSettings("Zhiyi", "ZhiyiPDFTranslator")

    def load_api_settings(self) -> ApiSettings:
        return ApiSettings(
            base_url=str(self._settings.value("api/base_url", "")),
            api_key=str(self._settings.value("api/api_key", "")),
            model=str(self._settings.value("api/model", "")),
        )

    def save_api_settings(self, settings: ApiSettings) -> None:
        self._settings.setValue("api/base_url", settings.base_url.strip())
        self._settings.setValue("api/api_key", settings.api_key.strip())
        self._settings.setValue("api/model", settings.model.strip())
        self._sync()

    def load_output_directory(self) -> Path:
        value = self._settings.value("output/directory", "")
        if value:
            return Path(str(value)).expanduser()
        return Path.home() / "Documents"

    def save_output_directory(self, path: Path) -> None:
        self._settings.setValue("output/directory", str(path))
        self._sync()

    def _sync(self) -> None:
        self._settings.sync()
        if self._settings.status() != QSettings.Status.NoError:
            raise OSError("无法保存设置，请检查当前用户的写入权限。")
