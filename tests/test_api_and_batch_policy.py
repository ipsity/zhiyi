import asyncio
import json
import sys
import time
from concurrent.futures import CancelledError
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import httpx
import pytest
from app.services.settings_service import ApiSettings
from app.services.settings_service import SettingsService
from app.services.translation_service import TranslationService
from openai import AsyncOpenAI
from pdf2zh_next.translator.document_checkpoint import DocumentCheckpoint
from pdf2zh_next.translator.document_dispatch import DocumentDispatch
from pdf2zh_next.translator.model_budget import BatchSizing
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


def test_header_budget_blocks_a_second_http_attempt(monkeypatch):
    launches = []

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
    assert launches[1] - launches[0] >= 0.14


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


def test_batch_size_backs_off_and_recovers_from_useful_results():
    sizing = BatchSizing()
    sizing.observe(900, 600, 1.0, 0.5, truncated=True)
    assert sizing.target == 600
    for _ in range(4):
        sizing.observe(575, 600, 1.0, 1, truncated=False)
    assert sizing.target == 750

    almost_complete = BatchSizing()
    almost_complete.observe(1000, 900, 1.0, 0.95, truncated=True)
    assert almost_complete.target is None
    almost_complete.observe(1000, 900, 1.0, 0.95, truncated=True)
    assert almost_complete.target == 900


def test_dispatch_reservations_account_for_full_token_cost():
    from pdf2zh_next.translator.rate_limiter.adaptive import dispatch_reservation

    gate = AdaptiveLimiter(8, fixed=True, tokens_per_minute=100)
    first = gate.try_reserve(80)
    assert first is not None
    assert gate.try_reserve(30) is None
    token = dispatch_reservation.set(first)
    try:
        request = gate.acquire(80)
        gate.release(request, status=200, reserved_tokens=80)
    finally:
        dispatch_reservation.reset(token)
        gate.discard_reservation(first)
    assert gate.try_reserve(30) is None
    assert gate.try_reserve(20) is not None
    assert gate.snapshot()["attempts"] == gate.snapshot()["dispatch_admissions"] == 1


def test_dispatch_priority_and_cancel_do_not_leave_queued_callbacks():
    limiter = AdaptiveLimiter(1, fixed=True)
    dispatch = DocumentDispatch(ThreadPoolExecutor(1), limiter)
    started, release = Event(), Event()

    def first():
        started.set()
        assert release.wait(5)

    try:
        running = dispatch.submit(0, first)
        assert started.wait(5)
        wait_a = dispatch.submit(0, lambda: pytest.fail("Cancelled batch executed"))
        wait_b = dispatch.submit(1, lambda: limiter.stop("finished fallback"))
        release.set()
        running.result(timeout=5)
        wait_b.result(timeout=5)
        with pytest.raises(CancelledError):
            wait_a.result(timeout=5)
        assert wait_a.cancelled()
    finally:
        release.set()
        dispatch.shutdown()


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
