from app.services.settings_service import SettingsService
from PySide6.QtCore import QSettings


def test_recent_results_store_engine_paths(tmp_path):
    service = SettingsService()
    service._settings = QSettings(
        str(tmp_path / "preferences.ini"), QSettings.Format.IniFormat
    )
    source = str(tmp_path / "论文.pdf")
    dual = tmp_path / "论文.zh.dual.pdf"
    mono = tmp_path / "论文.zh.mono.pdf"

    service.add_recent_result(source, dual, mono)
    assert service.load_recent_results()[0]["dual"] == str(dual)
    assert service.load_recent_results()[0]["mono"] == str(mono)

    service.add_recent_result(source, dual, None)
    entries = service.load_recent_results()
    assert len(entries) == 1
    assert entries[0]["mono"] == ""
