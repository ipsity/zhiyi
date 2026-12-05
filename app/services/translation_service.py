from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import aclosing
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from app.services.settings_service import ApiSettings
from openai import APIConnectionError
from openai import APIStatusError
from openai import APITimeoutError
from openai import AsyncOpenAI
from openai import BadRequestError
from pdf2zh_next.config.model import SettingsModel
from pdf2zh_next.config.model import TranslationSettings
from pdf2zh_next.config.translate_engine_model import OpenAICompatibleSettings
from pdf2zh_next.const import DEFAULT_CONFIG_DIR
from pdf2zh_next.high_level import do_translate_async_stream
from pdf2zh_next.translator.document_checkpoint import DocumentCheckpoint
from pdf2zh_next.translator.model_budget import ModelBudget
from pdf2zh_next.translator.rate_limiter.adaptive import MAX_ADAPTIVE_REQUESTS
from pdf2zh_next.translator.translator_impl.openai import rejected_option

logger = logging.getLogger(__name__)


def _checkpoint_path(pdf_file, settings):
    with pdf_file.open("rb") as source:
        fingerprint = hashlib.file_digest(source, "sha256")
    fingerprint.update(
        settings.translate_engine_settings.model_dump_json(
            exclude={"openai_api_key", "openai_compatible_api_key"}
        ).encode()
    )
    fingerprint.update(_checkpoint_options(settings.translation).encode())
    return DEFAULT_CONFIG_DIR / "checkpoints" / (fingerprint.hexdigest() + ".sqlite3")


def _checkpoint_options(translation):
    # Preserve the on-disk key used before capacity became internal.
    legacy_options = {}
    for key, value in translation.model_dump(mode="json", exclude={"output"}).items():
        if key == "qps":
            legacy_options.update(qps=4, adaptive_concurrency=True)
        else:
            legacy_options[key] = None if key == "pool_max_workers" else value
    return json.dumps(legacy_options, ensure_ascii=False, separators=(",", ":"))


def _paragraph_diagnostics(report_path: Path) -> dict:
    """Summarize paragraph-level fallback causes from BabelDOC tracking."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    result = {
        "fallback_paragraphs": 0,
        "quality_rejections": 0,
        "placeholder_failures": 0,
        "paragraph_translation_errors": 0,
    }
    quality_markers = (
        "same as input",
        "too long or too short",
        "edit distance is too small",
    )
    seen = set()
    for kind in ("page", "cross_page", "cross_column"):
        for group_index, group in enumerate(report.get(kind, [])):
            for item_index, item in enumerate(group.get("paragraph", [])):
                attempts = item.get("llm_translate_trackers") or []
                if not attempts:
                    continue
                identity = item.get("paragraph_id") or (
                    kind,
                    group_index,
                    item.get("multi_paragraph_id"),
                    item.get("multi_paragraph_index", item_index),
                )
                if identity in seen:
                    continue
                seen.add(identity)
                last = attempts[-1]
                result["fallback_paragraphs"] += int(
                    any(
                        bool(attempt.get("fallback_to_translate"))
                        for attempt in attempts
                    )
                )
                errors = [
                    str(attempt.get("error_message") or "").lower()
                    for attempt in attempts
                ]
                result["quality_rejections"] += int(
                    any(
                        any(marker in error for marker in quality_markers)
                        for error in errors
                    )
                )
                output = item.get("output")
                result["placeholder_failures"] += int(
                    bool(output and str(output).strip())
                    and not bool(last.get("placeholder_full_match"))
                    and not any(
                        any(marker in error for marker in quality_markers)
                        for error in errors
                    )
                )
                result["paragraph_translation_errors"] += int(
                    any(error for error in errors)
                )
    return result


class TranslationService:
    def __init__(self, *, fixed_concurrency: int | None = None) -> None:
        if (
            fixed_concurrency is not None
            and not 1 <= fixed_concurrency <= MAX_ADAPTIVE_REQUESTS
        ):
            raise ValueError("Concurrency must be between 1 and 32")
        self._fixed_concurrency = fixed_concurrency
        self._connection = None

    def validate_api_settings(self, api: ApiSettings) -> OpenAICompatibleSettings:
        if not api.base_url.strip() or not api.api_key.strip() or not api.model.strip():
            raise ValueError("请填写 Base URL、API Key 和模型名称。")
        url = urlsplit(api.base_url.strip())
        if url.scheme not in ("http", "https") or not url.hostname:
            raise ValueError("请输入有效的 HTTP 或 HTTPS Base URL。")
        settings = OpenAICompatibleSettings(
            openai_compatible_base_url=api.base_url,
            openai_compatible_api_key=api.api_key,
            openai_compatible_model=api.model,
        )
        settings.validate_settings()
        return settings

    async def test_connection(self, api: ApiSettings, *, reuse=False) -> str:
        if reuse and self._connection is not None and self._connection[0] == api:
            return self._connection[1]
        settings = self.validate_api_settings(api)
        model_budget = ModelBudget.for_endpoint(api.base_url, api.model)
        output_option = None
        try:
            async with AsyncOpenAI(
                api_key=settings.openai_compatible_api_key,
                base_url=settings.openai_compatible_base_url,
                timeout=15,
                max_retries=0,
            ) as client:
                for output_option in ("max_completion_tokens", "max_tokens", None):
                    options = {output_option: 128} if output_option else {}
                    try:
                        response = await client.chat.completions.create(
                            model=settings.openai_compatible_model,
                            messages=[
                                {
                                    "role": "user",
                                    "content": 'Return only this JSON object: {"status":"ok"}',
                                }
                            ],
                            **options,
                        )
                        break
                    except BadRequestError as error:
                        if output_option is None or not rejected_option(
                            error, output_option
                        ):
                            raise
        except APITimeoutError as error:
            raise RuntimeError("连接超时，请检查网络和服务状态。") from None
        except APIConnectionError as error:
            raise RuntimeError("无法连接服务，请检查网络和 Base URL。") from None
        except APIStatusError as error:
            message = {
                401: "API Key 无效，请检查密钥。",
                403: "服务拒绝访问，请检查 API Key 的权限。",
                404: "找不到接口或模型，请检查 Base URL 和模型名称。",
                429: "服务已限流或额度不足，请检查账户额度。",
            }.get(
                error.status_code,
                f"服务返回 HTTP {error.status_code}，请检查 API 配置。",
            )
            raise RuntimeError(message) from None
        if not response.choices or response.choices[0].message.content is None:
            raise RuntimeError("服务已响应，但没有返回文本。请检查模型配置。")
        try:
            json_ok = isinstance(json.loads(response.choices[0].message.content), dict)
        except ValueError:
            json_ok = False
        logger.info(
            "Connection capability JSON=%s Usage=%s output_parameter=%s budget=%s",
            json_ok,
            response.usage is not None,
            output_option,
            model_budget,
        )
        model_name = response.model or api.model
        self._connection = (api, model_name, output_option)
        return model_name

    async def translate(
        self,
        files: list[Path],
        output_directory: Path,
        api: ApiSettings,
    ) -> AsyncIterator[dict]:
        if not files:
            raise ValueError("请先添加 PDF 文件。")
        if len({file.stem.casefold() for file in files}) != len(files):
            raise ValueError("队列有同名 PDF，请分批翻译以免覆盖结果。")
        output_directory.mkdir(parents=True, exist_ok=True)
        engine = self.validate_api_settings(api)
        settings = SettingsModel(
            translate_engine_settings=engine,
            translation=TranslationSettings(
                lang_in="en",
                lang_out="zh",
                output=str(output_directory),
                no_auto_extract_glossary=True,
            ),
        )
        settings._fixed_translation_concurrency = self._fixed_concurrency
        if self._connection is not None and self._connection[0] == api:
            settings._checked_output_option = (self._connection[2],)
        settings.validate_settings()

        for pdf_file in files:
            run_metrics = []
            started = time.monotonic()
            yield {"type": "file_start", "source_file": str(pdf_file)}
            settings.translation.output = str(output_directory)
            settings._document_checkpoint = await asyncio.to_thread(
                _checkpoint_path, pdf_file, settings
            )
            checkpoint = DocumentCheckpoint(settings._document_checkpoint)
            with TemporaryDirectory(dir=output_directory, prefix=".zhiyi-") as folder:
                stage = Path(folder)
                settings.translation.output = folder
                settings._paragraph_report = stage / "translate_tracking.json"
                finish = None
                latest = {}
                try:
                    async with aclosing(
                        do_translate_async_stream(settings, pdf_file)
                    ) as stream:
                        async for event in stream:
                            kind = event["type"]
                            if kind == "request_activity":
                                latest = {
                                    key: value
                                    for key, value in event.items()
                                    if key != "type"
                                }
                            if kind == "finish":
                                finish = event
                                break
                            if kind == "error":
                                event["stats"] = await self._record_metrics(
                                    output_directory,
                                    pdf_file,
                                    started,
                                    None,
                                    None,
                                    [latest],
                                    status="error",
                                )
                            yield {**event, "source_file": str(pdf_file)}
                            if kind == "error":
                                return
                except asyncio.CancelledError:
                    await self._record_metrics(
                        output_directory,
                        pdf_file,
                        started,
                        None,
                        None,
                        [latest],
                        status="cancelled",
                    )
                    raise
                if finish is None or not settings._paragraph_report.is_file():
                    raise RuntimeError(f"{pdf_file.name} 缺少段落核对结果。")
                total, pending = await asyncio.to_thread(
                    checkpoint.reconcile,
                    settings._paragraph_report,
                    invalidate_replies=False,
                )
                run_metrics.append(
                    {
                        **finish.get("request_metrics", {}),
                        **await asyncio.to_thread(
                            _paragraph_diagnostics, settings._paragraph_report
                        ),
                        "pending_paragraphs": len(pending),
                    }
                )
                result = finish["translate_result"]
                paths = [Path(result.dual_pdf_path), Path(result.mono_pdf_path)]
                if any(
                    p.parent.resolve() != stage.resolve() or not p.is_file()
                    for p in paths
                ):
                    raise RuntimeError(f"{pdf_file.name} 的 PDF 尚未全部写出。")
                outputs = [
                    path.replace(
                        output_directory
                        / (path.stem + ".待补译.pdf" if pending else path.name)
                    )
                    for path in paths
                ]
                result.dual_pdf_path, result.mono_pdf_path = outputs
                for alias, original, published in zip(
                    ("no_watermark_dual_pdf_path", "no_watermark_mono_pdf_path"),
                    paths,
                    outputs,
                    strict=True,
                ):
                    if getattr(result, alias, None) == original:
                        setattr(result, alias, published)
                outcome = {
                    **finish,
                    "type": "partial" if pending else "finish",
                    "total": total,
                    "pending": len(pending),
                    "source_file": str(pdf_file),
                }
                outcome["stats"] = await self._record_metrics(
                    output_directory,
                    pdf_file,
                    started,
                    total,
                    len(pending),
                    run_metrics,
                    status=outcome["type"],
                )
                yield outcome

    async def _record_metrics(
        self, output, source, started, total, pending, passes, *, status
    ):
        stats = {
            "status": status,
            "seconds": round(time.monotonic() - started, 3),
            "fixed_concurrency": self._fixed_concurrency,
            "paragraphs": total,
            "failed_paragraphs": pending,
            "passes": passes,
        }
        path = output / f"{source.stem}.translation-stats.json"
        try:
            await asyncio.to_thread(
                path.write_text, json.dumps(stats, indent=2), encoding="utf-8"
            )
        except OSError:
            logger.warning("Could not write translation metrics", exc_info=True)
        return stats
