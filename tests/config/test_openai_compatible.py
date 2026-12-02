from pdf2zh_next.config.model import SettingsModel
from pdf2zh_next.config.translate_engine_model import OpenAICompatibleSettings
from pdf2zh_next.config.translate_engine_model import OpenAISettings


def test_openai_compatible_settings_transform_into_openai_translator_config():
    compatible = OpenAICompatibleSettings(
        openai_compatible_model="test-model",
        openai_compatible_base_url="https://api.example.test/v1/chat/completions/",
        openai_compatible_api_key="test-key",
        openai_compatible_timeout="30",
    )
    compatible.validate_settings()
    translated = compatible.transform()
    assert translated.openai_model == "test-model"
    assert translated.openai_base_url == "https://api.example.test/v1"
    assert translated.openai_api_key == "test-key"
    assert translated.openai_timeout == "30"


def test_settings_model_normalizes_openai_compatible_configuration():
    settings = SettingsModel(
        translate_engine_settings=OpenAICompatibleSettings(
            openai_compatible_model="test-model",
            openai_compatible_base_url="https://api.example.test/v1",
            openai_compatible_api_key="test-key",
        )
    )
    settings.validate_settings()
    assert isinstance(settings.translate_engine_settings, OpenAISettings)
    assert settings.translate_engine_settings.openai_model == "test-model"
    assert settings.term_extraction_engine_settings is settings.translate_engine_settings


def test_openai_compatible_settings_require_api_configuration():
    settings = OpenAICompatibleSettings()
    try:
        settings.validate_settings()
    except ValueError as error:
        assert "API key is required" in str(error)
    else:
        raise AssertionError("Expected missing OpenAI-compatible credentials to fail")
