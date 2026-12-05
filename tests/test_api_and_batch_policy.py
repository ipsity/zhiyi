import asyncio
import json
import sys
import time

import httpx
import pytest
from app.services.settings_service import ApiSettings
from app.services.settings_service import SettingsService
from app.services.translation_service import TranslationService
from openai import AsyncOpenAI
from pdf2zh_next.translator.document_checkpoint import DocumentCheckpoint
from pdf2zh_next.translator.model_budget import ModelBudget
from pdf2zh_next.translator.model_budget import split_single_prompt
from pdf2zh_next.translator.rate_limiter.adaptive import AdaptiveLimiter
from pdf2zh_next.translator.translator_impl.openai import TranslationHTTPClient
from PySide6.QtCore import QSettings


def test_stored_batch_policy_pins_algorithm_as_well_as_budget(tmp_path):
    old = DocumentCheckpoint(tmp_path / "old.sqlite")
    old.batch_limits((800, 1200, 4096))
    legacy = DocumentCheckpoint(tmp_path / "legacy.sqlite")
    legacy.translate("source", False, lambda _: "译文", lambda _: None)
    new = DocumentCheckpoint(tmp_path / "new.sqlite")
    preferred = ModelBudget(16000, 4000, "cl100k_base").batch_policy()
    assert old.batch_policy(preferred) == {"version": 1, "limits": (800, 1200, 4096)}
    assert legacy.batch_policy(preferred) == {"version": 0, "limits": None}
    saved = new.batch_policy(preferred)
    assert DocumentCheckpoint(new.path).batch_policy({}) == saved


def test_long_fallback_preserves_text_boundaries_and_markup():
    marker = "\n\nNow translate the following text:\n\n"
    prefix = "Do not change placeholders." + marker
    source = "Many adjacent sentences explain {v1} in detail. " * 95
    annotated = "<style id='1'>We prove the formula {v2} here.</style>\n"
    source = annotated + source
    parts = split_single_prompt(prefix + source, ModelBudget(4096, 640, "conservative"))
    reconstructed = [part.removeprefix(prefix) for part in parts]
    assert len(parts) > 3
    assert "".join(reconstructed) == source
    assert sum(annotated in part for part in reconstructed) == 1
    assert all(part.count("<style") == part.count("</style>") for part in reconstructed)


def test_header_budget_does_not_block_a_second_http_attempt(monkeypatch):
    launches = []
    monkeypatch.setattr("pdf2zh_next.translator.rate_limiter.adaptive.time",
                        type("Clock", (), {"monotonic": staticmethod(lambda: 1.0)}))

    def send(_client, request, **_kwargs):
        launches.append(time.monotonic())
        return httpx.Response(
            200,
            request=request,
            headers={
                "x-ratelimit-limit-requests": "1",
                "x-ratelimit-remaining-requests": "0",
                "x-ratelimit-reset-requests": "150ms",
            },
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    with TranslationHTTPClient(AdaptiveLimiter()) as client:
        client.get("https://test.invalid")
        client.get("https://test.invalid")
    assert len(launches) == 2


def test_connection_probe_adopts_supported_output_parameter(monkeypatch):
    bodies = []

    async def send(request):
        body = json.loads(request.content)
        bodies.append(body)
        if "max_completion_tokens" in body:
            return httpx.Response(
                400,
                request=request,
                json={
                    "error": {
                        "param": "max_completion_tokens",
                        "code": "unsupported_parameter",
                    }
                },
            )
        return httpx.Response(
            200,
            request=request,
            json={
                "model": "compatible",
                "choices": [{"message": {"content": '{"status":"ok"}'}}],
            },
        )

    def mock_client(**kwargs):
        transport = httpx.MockTransport(send)
        return AsyncOpenAI(**kwargs, http_client=httpx.AsyncClient(transport=transport))

    monkeypatch.setattr("app.services.translation_service.AsyncOpenAI", mock_client)
    service = TranslationService()
    api = ApiSettings("https://test.invalid/v1", "test", "compatible")
    assert asyncio.run(service.test_connection(api)) == "compatible"
    assert asyncio.run(service.test_connection(api, reuse=True)) == "compatible"
    assert len(bodies) == 2 and bodies[-1]["max_tokens"] == 128


def test_batch_truncation_widens_only_within_the_planned_ceiling():
    gate = AdaptiveLimiter()
    assert gate.batch_output_limit(800, 1100) == 800
    gate.record_batch_request(700)
    gate.count_truncation(batch=True)
    assert gate.batch_output_limit(800, 1100) == 1100


def test_document_admission_only_limits_concurrency():
    gate = AdaptiveLimiter(2, fixed=True)
    first, delay = gate.try_start(80000)
    assert first is not None and delay == 0
    assert gate.try_start(30000)[0] is not None
    assert gate.try_start(1)[0] is None
    gate.release(first, status=200, reserved_tokens=80000)
    assert gate.try_start(30000)[0] is not None


@pytest.mark.skipif(sys.platform != "win32", reason="Requires Windows DPAPI")
def test_existing_desktop_key_migrates_to_dpapi(tmp_path):
    path = str(tmp_path / "test.ini")
    service = SettingsService()
    service._settings = QSettings(path, QSettings.Format.IniFormat)
    service._settings.setValue("api/api_key", "legacy-测试-secret")
    assert service.load_api_settings().api_key == "legacy-测试-secret"
    assert not service._settings.contains("api/api_key")
    protected = service._settings.value("api/api_key_protected")
    assert protected and "legacy" not in protected
    service._settings = QSettings(path, QSettings.Format.IniFormat)
    assert service.load_api_settings().api_key == "legacy-测试-secret"
