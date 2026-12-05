import importlib
import logging
import os

from pdf2zh_next.config.model import SettingsModel
from pdf2zh_next.config.translate_engine_model import (
    NOT_SUPPORTED_TRANSLATION_ENGINE_SETTING_TYPE,
)
from pdf2zh_next.config.translate_engine_model import TRANSLATION_ENGINE_METADATA
from pdf2zh_next.config.translate_engine_model import OpenAISettings
from pdf2zh_next.config.translate_engine_model import TranslateEngineSettingError
from pdf2zh_next.translator.base_rate_limiter import BaseRateLimiter
from pdf2zh_next.translator.base_translator import BaseTranslator
from pdf2zh_next.translator.rate_limiter.adaptive import AdaptiveLimiter
from pdf2zh_next.translator.rate_limiter.qps_rate_limiter import QPSRateLimiter

logger = logging.getLogger(__name__)


def get_rate_limiter(qps: int | None) -> BaseRateLimiter | None:
    """Create rate limiter based on qps value."""
    if qps and qps > 0:
        return QPSRateLimiter(qps)
    return None


def _create_translator_instance(
    settings: SettingsModel,
    translator_config,
    rate_limiter: BaseRateLimiter | None,
    enforce_glossary_support: bool = True,
    admission: AdaptiveLimiter | None = None,
) -> (BaseTranslator, int | None, int | None):
    """Create translator instance from translator_config.

    Args:
        settings: Global settings model.
        translator_config: Concrete translation engine settings instance.
        rate_limiter: Rate limiter for this translator.
        enforce_glossary_support: Whether to enforce glossary + LLM support check.
    """
    if isinstance(translator_config, NOT_SUPPORTED_TRANSLATION_ENGINE_SETTING_TYPE):
        raise TranslateEngineSettingError(
            f"{translator_config.translate_engine_type} is not supported, Please use other translator!"
        )

    for metadata in TRANSLATION_ENGINE_METADATA:
        if isinstance(translator_config, metadata.setting_model_type):
            translate_engine_type = metadata.translate_engine_type
            logger.info(f"Using {translate_engine_type} translator")
            model_name = f"pdf2zh_next.translator.translator_impl.{translate_engine_type.lower()}"
            module = importlib.import_module(model_name)

            if (
                enforce_glossary_support
                and settings.translation.glossaries
                and not metadata.support_llm
            ):
                raise TranslateEngineSettingError(
                    f"{translate_engine_type} does not support glossary. Please choose a different translator or remove the glossary."
                )
            temp_settings = settings.model_copy()
            temp_settings.translate_engine_settings = translator_config
            translator_type = getattr(module, f"{translate_engine_type}Translator")
            if isinstance(translator_config, OpenAISettings):
                translator = translator_type(temp_settings, None, admission=admission)
            else:
                translator = translator_type(temp_settings, rate_limiter)
            recommended_qps = None
            recommended_pool_max_workers = None
            if getattr(translator, "pdf2zh_next_recommended_qps", None):
                recommended_qps = translator.pdf2zh_next_recommended_qps
            if getattr(translator, "pdf2zh_next_recommended_pool_max_workers", None):
                recommended_pool_max_workers = (
                    translator.pdf2zh_next_recommended_pool_max_workers
                )

            # Health check: perform a short translation ignoring cache to validate translator availability
            checkpoint = getattr(translator, "checkpoint", None)
            scheduled_document = settings._paragraph_report and isinstance(
                translator_config, OpenAISettings
            )
            if (
                not scheduled_document
                and admission is None
                and (checkpoint is None or not checkpoint.has_replies())
            ):
                translator.translate("Hello", ignore_cache=True)
            return translator, recommended_qps, recommended_pool_max_workers

    raise ValueError("No translator found")


def get_translator(settings: SettingsModel) -> BaseTranslator:
    """Get main translator instance according to translate_engine_settings."""
    translator_config = settings.translate_engine_settings
    rate_limiter = (
        None
        if isinstance(translator_config, OpenAISettings)
        else get_rate_limiter(settings.translation.qps)
    )
    translator, recommended_qps, recommended_pool_max_workers = (
        _create_translator_instance(
            settings=settings,
            translator_config=translator_config,
            rate_limiter=rate_limiter,
            enforce_glossary_support=True,
        )
    )
    if recommended_qps:
        settings.translation.qps = recommended_qps
        logger.info(f"Updated qps to {recommended_qps}")
    if isinstance(translator_config, OpenAISettings):
        settings.translation.pool_max_workers = translator.admission.maximum
    elif recommended_pool_max_workers:
        settings.translation.pool_max_workers = recommended_pool_max_workers
        logger.info(f"Updated pool max workers to {recommended_pool_max_workers}")
    return translator


def get_term_translator(
    settings: SettingsModel, main_translator: BaseTranslator | None = None
) -> BaseTranslator | None:
    """Get term-extraction translator instance if configured.

    The same OpenAI connection and model reuse the main translator's budget.
    """
    translator_config = settings.term_extraction_engine_settings
    if translator_config is None:
        return None

    admission = None
    main_config = settings.translate_engine_settings
    if isinstance(translator_config, OpenAISettings):
        rate_limiter = None
        if isinstance(main_config, OpenAISettings) and _openai_target(
            main_config
        ) == _openai_target(translator_config):
            admission = getattr(main_translator, "admission", None)
    else:
        rate_limiter = get_rate_limiter(
            settings.translation.term_qps or settings.translation.qps
        )
    term_limits = settings.translation.model_copy(
        update={
            "pool_max_workers": settings.translation.term_pool_max_workers
            or settings.translation.pool_max_workers,
        }
    )

    translator, recommended_qps, recommended_pool_max_workers = (
        _create_translator_instance(
            settings=settings.model_copy(update={"translation": term_limits}),
            translator_config=translator_config,
            rate_limiter=rate_limiter,
            enforce_glossary_support=False,
            admission=admission,
        )
    )
    if recommended_qps:
        settings.translation.term_qps = recommended_qps
        logger.info(f"Updated term qps to {recommended_qps}")
    if isinstance(translator_config, OpenAISettings):
        settings.translation.term_pool_max_workers = translator.admission.maximum
    elif recommended_pool_max_workers:
        settings.translation.term_pool_max_workers = recommended_pool_max_workers
        logger.info(f"Updated term pool max workers to {recommended_pool_max_workers}")
    return translator


def _openai_target(settings: OpenAISettings) -> tuple[str, str, str | None]:
    return (
        (
            settings.openai_base_url
            or os.getenv("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/"),
        settings.openai_model,
        settings.openai_api_key,
    )
