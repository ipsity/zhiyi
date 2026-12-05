import logging
import re
import typing
from dataclasses import dataclass
from inspect import getdoc
from types import NoneType
from typing import Literal
from typing import TypeAlias

from pydantic import BaseModel
from pydantic import Field
from pydantic import PrivateAttr
from pydantic import create_model

logger = logging.getLogger(__name__)


def _clean_string(value: str | None) -> str | None:
    if value is None:
        return None
    return value.strip()


def _clean_url(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip().rstrip("/")
    cleaned = re.sub(r"/chat/completions/?$", "", cleaned)
    return cleaned.rstrip("/")


def _check_if_positive_float(value: str | None, field: str = "Value") -> str | None:
    if value is None:
        return None
    try:
        number = float(value)
    except ValueError as error:
        raise ValueError(f"{field} must be a float") from error
    if number <= 0:
        raise ValueError(f"{field} must be greater than 0")
    return value


class TranslateEngineSettingError(Exception):
    """Invalid translation engine configuration."""

    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


class OpenAISettings(BaseModel):
    """OpenAI API settings used internally by the translator."""

    _openai_extra_body: dict[str, typing.Any] | None = PrivateAttr(default=None)

    translate_engine_type: Literal["OpenAI"] = Field(default="OpenAI")
    support_llm: Literal["yes", "no"] = Field(default="yes")
    openai_model: str = Field(default="gpt-4o-mini")
    openai_base_url: str | None = Field(default=None)
    openai_api_key: str | None = Field(default=None)
    openai_timeout: str | None = Field(default=None)
    openai_temperature: str | None = Field(default=None)
    openai_reasoning_effort: str | None = Field(default=None)
    openai_enable_json_mode: bool | None = Field(default=None)
    openai_send_temprature: bool | None = Field(default=None)
    openai_send_reasoning_effort: bool | None = Field(default=None)

    def validate_settings(self) -> None:
        if not self.openai_api_key:
            raise ValueError("OpenAI API key is required")
        self.openai_api_key = _clean_string(self.openai_api_key)
        self.openai_base_url = _clean_url(self.openai_base_url)
        self.openai_model = _clean_string(self.openai_model) or ""
        self.openai_timeout = _check_if_positive_float(
            _clean_string(self.openai_timeout), field="Timeout"
        )
        self.openai_temperature = _clean_string(self.openai_temperature)
        self.openai_reasoning_effort = _clean_string(self.openai_reasoning_effort)
        if self.openai_send_temprature:
            if not self.openai_temperature:
                raise ValueError("Temperature is required when send temperature is enabled")
            try:
                float(self.openai_temperature)
            except ValueError as error:
                raise ValueError("Temperature must be a float") from error
        if self.openai_send_reasoning_effort and not self.openai_reasoning_effort:
            raise ValueError(
                "Reasoning effort is required when send reasoning effort is enabled"
            )


class OpenAICompatibleSettings(BaseModel):
    """Settings for any service implementing the OpenAI chat completions API."""

    translate_engine_type: Literal["OpenAICompatible"] = Field(
        default="OpenAICompatible"
    )
    support_llm: Literal["yes", "no"] = Field(default="yes")
    openai_compatible_model: str = Field(default="gpt-4o-mini")
    openai_compatible_base_url: str | None = Field(default=None)
    openai_compatible_api_key: str | None = Field(default=None)
    openai_compatible_timeout: str | None = Field(default=None)
    openai_compatible_temperature: str | None = Field(default=None)
    openai_compatible_reasoning_effort: str | None = Field(default=None)
    openai_compatible_send_temperature: bool | None = Field(default=None)
    openai_compatible_send_reasoning_effort: bool | None = Field(default=None)
    openai_compatible_enable_json_mode: bool | None = Field(default=None)

    def validate_settings(self) -> None:
        if not self.openai_compatible_api_key:
            raise ValueError("OpenAI Compatible API key is required")
        if not self.openai_compatible_base_url:
            raise ValueError("OpenAI Compatible base URL is required")
        if not self.openai_compatible_model:
            raise ValueError("OpenAI Compatible model is required")
        self.openai_compatible_api_key = _clean_string(
            self.openai_compatible_api_key
        )
        self.openai_compatible_base_url = _clean_url(
            self.openai_compatible_base_url
        )
        self.openai_compatible_model = _clean_string(
            self.openai_compatible_model
        ) or ""
        self.openai_compatible_timeout = _check_if_positive_float(
            _clean_string(self.openai_compatible_timeout), field="Timeout"
        )
        self.openai_compatible_temperature = _clean_string(
            self.openai_compatible_temperature
        )
        self.openai_compatible_reasoning_effort = _clean_string(
            self.openai_compatible_reasoning_effort
        )
        if self.openai_compatible_send_temperature:
            if not self.openai_compatible_temperature:
                raise ValueError(
                    "Temperature is required when send temperature is enabled"
                )
            try:
                float(self.openai_compatible_temperature)
            except ValueError as error:
                raise ValueError("Temperature must be a float") from error
        if (
            self.openai_compatible_send_reasoning_effort
            and not self.openai_compatible_reasoning_effort
        ):
            raise ValueError(
                "Reasoning effort is required when send reasoning effort is enabled"
            )

    def transform(self) -> OpenAISettings:
        return OpenAISettings(
            openai_model=self.openai_compatible_model,
            openai_api_key=self.openai_compatible_api_key,
            openai_base_url=self.openai_compatible_base_url,
            openai_timeout=self.openai_compatible_timeout,
            openai_temperature=self.openai_compatible_temperature,
            openai_reasoning_effort=self.openai_compatible_reasoning_effort,
            openai_send_temprature=self.openai_compatible_send_temperature,
            openai_send_reasoning_effort=self.openai_compatible_send_reasoning_effort,
            openai_enable_json_mode=self.openai_compatible_enable_json_mode,
        )


TRANSLATION_ENGINE_SETTING_TYPE: TypeAlias = OpenAISettings | OpenAICompatibleSettings
TERM_EXTRACTION_ENGINE_SETTING_TYPE: TypeAlias = (
    OpenAISettings | OpenAICompatibleSettings
)
NOT_SUPPORTED_TRANSLATION_ENGINE_SETTING_TYPE: TypeAlias = NoneType
_DEFAULT_TRANSLATION_ENGINE = OpenAICompatibleSettings


@dataclass
class TranslationEngineMetadata:
    translate_engine_type: str
    cli_flag_name: str
    cli_detail_field_name: str | None
    setting_model_type: type[BaseModel]
    support_llm: bool

    def __init__(self, setting_model_type: type[BaseModel]) -> None:
        self.translate_engine_type = setting_model_type.model_fields[
            "translate_engine_type"
        ].default
        self.cli_flag_name = self.translate_engine_type.lower()
        self.cli_detail_field_name = self.cli_flag_name + "_detail"
        self.setting_model_type = setting_model_type
        self.support_llm = True


TRANSLATION_ENGINE_METADATA = [
    TranslationEngineMetadata(OpenAISettings),
    TranslationEngineMetadata(OpenAICompatibleSettings),
]
TRANSLATION_ENGINE_METADATA_MAP = {
    metadata.translate_engine_type: metadata
    for metadata in TRANSLATION_ENGINE_METADATA
}


def _build_term_setting_model(setting_model_type: type[BaseModel]) -> type[BaseModel]:
    fields: dict[str, tuple[typing.Any, Field]] = {}
    base_to_term_field_map: dict[str, str] = {}
    for name, model_field in setting_model_type.model_fields.items():
        new_name = name if name in ("translate_engine_type", "support_llm") else f"term_{name}"
        base_to_term_field_map[name] = new_name
        fields[new_name] = (
            model_field.annotation,
            Field(
                default=model_field.default,
                description=model_field.description,
                default_factory=model_field.default_factory,
                alias=model_field.alias,
                discriminator=model_field.discriminator,
                json_schema_extra=model_field.json_schema_extra,
            ),
        )
    term_model = create_model(f"Term{setting_model_type.__name__}", **fields)
    base_doc = getdoc(setting_model_type) or setting_model_type.__doc__ or ""
    term_model.__doc__ = f"Term settings based on: {base_doc}"

    def to_base_settings(self):
        return setting_model_type(
            **{
                base_name: getattr(self, term_name)
                for base_name, term_name in base_to_term_field_map.items()
            }
        )

    term_model.to_base_settings = to_base_settings
    return term_model


@dataclass
class TermTranslationEngineMetadata:
    translate_engine_type: str
    cli_flag_name: str
    cli_detail_field_name: str | None
    term_setting_model_type: type[BaseModel]


TERM_EXTRACTION_ENGINE_METADATA = [
    TermTranslationEngineMetadata(
        metadata.translate_engine_type,
        metadata.cli_flag_name,
        metadata.cli_detail_field_name,
        _build_term_setting_model(metadata.setting_model_type),
    )
    for metadata in TRANSLATION_ENGINE_METADATA
]
TERM_EXTRACTION_ENGINE_METADATA_MAP = {
    metadata.translate_engine_type: metadata
    for metadata in TERM_EXTRACTION_ENGINE_METADATA
}
DEFAULT_TRANSLATION_ENGINE_METADATA = TRANSLATION_ENGINE_METADATA_MAP[
    _DEFAULT_TRANSLATION_ENGINE.model_fields["translate_engine_type"].default
]
