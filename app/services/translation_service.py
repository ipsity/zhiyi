from __future__ import annotations

import asyncio
import hashlib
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
from pdf2zh_next.config.model import SettingsModel
from pdf2zh_next.config.model import TranslationSettings
from pdf2zh_next.config.translate_engine_model import OpenAICompatibleSettings
from pdf2zh_next.high_level import do_translate_async_stream
from pdf2zh_next.const import DEFAULT_CONFIG_DIR
from pdf2zh_next.translator.document_checkpoint import DocumentCheckpoint


def _checkpoint_path(pdf_file, settings):
    with pdf_file.open("rb") as source:
        fingerprint = hashlib.file_digest(source, "sha256")
    fingerprint.update(
        settings.translate_engine_settings.model_dump_json(
            exclude={"openai_api_key", "openai_compatible_api_key"}
        ).encode()
    )
    fingerprint.update(
        settings.translation.model_dump_json(exclude={"output"}).encode()
    )
    return DEFAULT_CONFIG_DIR / "checkpoints" / (fingerprint.hexdigest() + ".sqlite3")


class TranslationService:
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

    async def test_connection(self, api: ApiSettings) -> str:
        settings = self.validate_api_settings(api)
        try:
            async with AsyncOpenAI(
                api_key=settings.openai_compatible_api_key,
                base_url=settings.openai_compatible_base_url,
                timeout=15,
                max_retries=0,
            ) as client:
                response = await client.chat.completions.create(
                    model=settings.openai_compatible_model,
                    messages=[{"role": "user", "content": "Reply with exactly: OK"}],
                    max_completion_tokens=32,
                )
        except APITimeoutError as error:
            raise RuntimeError("连接超时，请检查网络和服务状态。") from error
        except APIConnectionError as error:
            raise RuntimeError("无法连接服务，请检查网络和 Base URL。") from error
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
            raise RuntimeError(message) from error
        if not response.choices or response.choices[0].message.content is None:
            raise RuntimeError("服务已响应，但没有返回文本。请检查模型配置。")
        return response.model or api.model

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
                adaptive_concurrency=True,
            ),
        )
        settings.validate_settings()

        for pdf_file in files:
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
                partial = None
                for attempt in range(2):
                    finish = None
                    settings._paragraph_report.unlink(missing_ok=True)
                    async with aclosing(
                        do_translate_async_stream(settings, pdf_file)
                    ) as stream:
                        async for event in stream:
                            if event["type"] == "finish":
                                finish = event
                                break
                            if event["type"] == "error" and partial:
                                break
                            yield {**event, "source_file": str(pdf_file)}
                            if event["type"] == "error":
                                return
                    if finish is None and partial:
                        yield partial
                        break
                    if finish is None or not settings._paragraph_report.is_file():
                        raise RuntimeError(f"{pdf_file.name} 缺少段落核对结果。")
                    total, pending = await asyncio.to_thread(
                        checkpoint.reconcile, settings._paragraph_report
                    )
                    result = finish["translate_result"]
                    paths = [Path(result.dual_pdf_path), Path(result.mono_pdf_path)]
                    if any(
                        p.parent.resolve() != stage.resolve() or not p.is_file()
                        for p in paths
                    ):
                        raise RuntimeError(f"{pdf_file.name} 的 PDF 尚未全部写出。")
                    outputs = []
                    for path in paths:
                        name = path.stem + ".待补译.pdf" if pending else path.name
                        outputs.append(path.replace(output_directory / name))
                    result.dual_pdf_path, result.mono_pdf_path = outputs
                    for alias, original, published in zip(
                        ("no_watermark_dual_pdf_path", "no_watermark_mono_pdf_path"),
                        paths,
                        outputs,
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
                    if pending and attempt == 0:
                        partial = outcome
                        yield {**outcome, "type": "repair"}
                        continue
                    yield outcome
                    break
