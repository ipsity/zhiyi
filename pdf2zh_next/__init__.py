from pdf2zh_next.config import ConfigManager
from pdf2zh_next.config import BasicSettings
from pdf2zh_next.config import OpenAICompatibleSettings
from pdf2zh_next.config import OpenAISettings
from pdf2zh_next.config import PDFSettings
from pdf2zh_next.config import SettingsModel
from pdf2zh_next.config import TranslationSettings
from pdf2zh_next.config import WatermarkOutputMode
from pdf2zh_next.high_level import create_babeldoc_config
from pdf2zh_next.high_level import do_translate_async_stream
from pdf2zh_next.high_level import do_translate_file
from pdf2zh_next.high_level import do_translate_file_async

__version__ = "2.10.2"
__author__ = "Byaidu, awwaawwa"
__license__ = "AGPL-3.0"
__maintainer__ = "awwaawwa"
__email__ = "aw@funstory.ai"

__all__ = [
    "SettingsModel",
    "BasicSettings",
    "OpenAISettings",
    "OpenAICompatibleSettings",
    "PDFSettings",
    "TranslationSettings",
    "WatermarkOutputMode",
    "do_translate_file_async",
    "do_translate_file",
    "do_translate_async_stream",
    "create_babeldoc_config",
    "ConfigManager",
]
