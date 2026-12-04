import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from threading import Event
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import openai
from openai import OpenAI
from pdf2zh_next.config.model import SettingsModel
from pdf2zh_next.config.model import TranslationSettings
from pdf2zh_next.config.translate_engine_model import OpenAISettings
from pdf2zh_next.translator.rate_limiter.adaptive import AdaptiveLimiter
from pdf2zh_next.translator.rate_limiter.qps_rate_limiter import QPSRateLimiter
from pdf2zh_next.translator.translator_impl.openai import OpenAITranslator
from pdf2zh_next.translator.translator_impl.openai import TranslationHTTPClient


def test_pools_share_http_capacity(monkeypatch):
    lock = Lock()
    release = Event()
    both_active = Event()
    active = peak = 0

    def send(client, request, **kwargs):  # noqa: ARG001
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
            if active == 2:
                both_active.set()
        try:
            assert release.wait(5)
            return httpx.Response(200, request=request)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(httpx.Client, "send", send)
    limiter = Mock()
    with TranslationHTTPClient(2, limiter) as client, ThreadPoolExecutor(8) as pool:
        futures = [pool.submit(client.get, "https://test.invalid") for _ in range(8)]
        try:
            assert both_active.wait(5)
            assert limiter.wait.call_count == 2
        finally:
            release.set()
        assert all(f.result().status_code == 200 for f in futures)
    assert peak == 2
    assert limiter.wait.call_count == 8


def test_sdk_retry_reenters_rate_limiter(monkeypatch):
    statuses = iter([429, 200])

    def send(client, request, **kwargs):  # noqa: ARG001
        return httpx.Response(
            next(statuses),
            headers={"retry-after-ms": "1"},
            request=request,
            json={"object": "list", "data": []},
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    limiter = Mock()
    with OpenAI(api_key="test", http_client=TranslationHTTPClient(1, limiter)) as sdk:
        assert sdk.models.list().data == []
    assert limiter.wait.call_count == 2


def _make_translator(
    limiter=None, *, adaptive=False, checkpoint=None
) -> OpenAITranslator:
    settings = SettingsModel(
        translate_engine_settings=OpenAISettings(
            openai_base_url="https://test.invalid",
            openai_api_key="test",
            openai_model="test-model",
        ),
        translation=TranslationSettings(
            qps=64, pool_max_workers=4, adaptive_concurrency=adaptive
        ),
    )
    settings._document_checkpoint = checkpoint
    return OpenAITranslator(settings, limiter or QPSRateLimiter(64))


def _completion(text: str = "译文"):
    return SimpleNamespace(
        usage=None,
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
    )


def test_qps_limiter_cooldown_pauses_all_workers():
    limiter = QPSRateLimiter(1000)
    limiter.report_rate_limited(0.2)
    started = time.monotonic()
    limiter.wait()
    assert time.monotonic() - started >= 0.15


def test_waiters_do_not_reserve_future_qps_slots():
    limiter = QPSRateLimiter(20)
    limiter.report_rate_limited(0.25)
    deadline = limiter.cooldown_until
    with ThreadPoolExecutor(4) as pool:
        futures = [pool.submit(limiter.wait) for _ in range(4)]
        time.sleep(0.05)
        assert limiter.next_request_time < deadline
        for future in futures:
            future.result(timeout=2)


def test_adaptive_admission_probes_more_capacity_with_a_backlog(monkeypatch):
    lock = Lock()
    active = peak = 0

    def send(_client, request, **_kwargs):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            time.sleep(0.05)
            return httpx.Response(200, request=request)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(httpx.Client, "send", send)
    fixed_limiter = Mock()
    with (
        TranslationHTTPClient(8, fixed_limiter, adaptive=True) as client,
        ThreadPoolExecutor(16) as pool,
    ):
        assert client.admission.limit == 2
        for response in pool.map(client.get, ["https://test.invalid"] * 64):
            assert response.status_code == 200
        assert client.admission.limit == 8
    assert 4 < peak <= 8
    fixed_limiter.wait.assert_not_called()


def test_slow_first_replies_do_not_hold_the_initial_window(monkeypatch):
    monkeypatch.setattr(
        "pdf2zh_next.translator.rate_limiter.adaptive._STARTUP_PROBE_INTERVAL", 0.05
    )
    gate = AdaptiveLimiter(8)
    initial = [gate.acquire(), gate.acquire()]
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(gate.acquire), pool.submit(gate.acquire)]
        try:
            probes = [future.result(timeout=2) for future in futures]
            assert gate.snapshot()["in_flight"] == 4
            assert all(ticket.generation == initial[0].generation for ticket in probes)
        finally:
            for ticket in initial:
                gate.release(ticket, status=200)
        for future in futures:
            gate.release(future.result(timeout=2), status=200)


def test_startup_probe_stops_in_response_to_congestion(monkeypatch):
    monkeypatch.setattr(
        "pdf2zh_next.translator.rate_limiter.adaptive._STARTUP_PROBE_INTERVAL", 0.01
    )
    gate = AdaptiveLimiter(8)
    rejected, remaining = gate.acquire(), gate.acquire()
    gate.release(rejected, status=429, retry_after=0.25)
    waiting = Event()

    def acquire():
        ticket = gate.acquire()
        waiting.set()
        return ticket

    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(acquire)
        try:
            assert not waiting.wait(0.4)
            assert gate.snapshot()["limit"] == 1
        finally:
            gate.release(remaining, status=200)
        gate.release(future.result(timeout=2), status=200)


def test_desktop_auto_pacing_ignores_legacy_qps(tmp_path):
    for checkpoint, expected_interval in (
        (None, 0.25),
        (tmp_path / "resume.sqlite", 0),
    ):
        translator = _make_translator(
            QPSRateLimiter(4), adaptive=True, checkpoint=checkpoint
        )
        with translator.client:
            assert (
                translator.client._client.admission._minimum_spacing
                == expected_interval
            )


def test_adaptive_retry_pauses_other_senders_and_recovers(monkeypatch):
    barrier = Barrier(2)
    lock = Lock()
    rejected = []
    started = []
    translator = _make_translator(adaptive=True)

    def send(_client, request, **_kwargs):
        with lock:
            started.append(time.monotonic())
            number = len(started)
        if number <= 2:
            barrier.wait(timeout=5)
            with lock:
                rejected.append(time.monotonic())
            return httpx.Response(
                429,
                headers={"Retry-After-Ms": "350"},
                request=request,
                json={"error": {"message": "Try again later"}},
            )
        time.sleep(0.04)
        return httpx.Response(
            200,
            request=request,
            json={"choices": [{"message": {"content": "译文"}}]},
        )

    monkeypatch.setattr(httpx.Client, "send", send)

    def translate(index):
        return translator.translate(str(index), ignore_cache=True)

    with translator.client, ThreadPoolExecutor(8) as pool:
        assert list(pool.map(translate, range(16))) == ["译文"] * 16
        assert translator.client._client.admission.limit == 4
    assert len(started) == 18
    assert started[2] >= max(rejected) + 0.34


def test_adaptive_admission_backs_off_when_response_latency_stays_high(monkeypatch):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(
        "pdf2zh_next.translator.rate_limiter.adaptive.time",
        SimpleNamespace(monotonic=lambda: clock.now),
    )
    limiter = AdaptiveLimiter(4)
    monkeypatch.setattr(limiter, "_waiting", 1)

    for _ in range(5):
        request = limiter.acquire()
        clock.now += 0.25
        limiter.release(request, status=200)
    assert limiter.limit == 4

    for _ in range(8):
        request = limiter.acquire()
        clock.now += 0.75
        limiter.release(request, status=200)
    assert limiter.limit == 2


def test_transient_errors_are_retried(monkeypatch):
    translator = _make_translator()
    monkeypatch.setattr(
        "pdf2zh_next.translator.translator_impl.openai.random.uniform",
        lambda *_args: 0.0,
    )
    calls = 0

    def create(**_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise openai.APITimeoutError(
                request=httpx.Request("POST", "https://test.invalid")
            )
        return _completion()

    monkeypatch.setattr(translator.client.chat.completions, "create", create)
    assert translator.translate("hello", ignore_cache=True) == "译文"
    assert calls == 2


def test_rate_limit_error_pauses_every_worker(monkeypatch):
    limiter = QPSRateLimiter(64)
    translator = _make_translator(limiter)
    calls = 0

    def create(**_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            response = httpx.Response(
                429,
                headers={"retry-after-ms": "40"},
                request=httpx.Request("POST", "https://test.invalid"),
            )
            raise openai.RateLimitError("rate limited", response=response, body=None)
        return _completion()

    monkeypatch.setattr(translator.client.chat.completions, "create", create)
    started = time.monotonic()
    assert translator.translate("hello", ignore_cache=True) == "译文"
    assert calls == 2
    assert limiter.cooldown_until >= started + 0.03


def test_identical_inflight_texts_share_one_request(monkeypatch):
    translator = _make_translator()
    monkeypatch.setattr(translator.cache, "get", lambda _text: None)
    monkeypatch.setattr(translator.cache, "set", lambda _text, _value: None)
    calls = 0
    lock = Lock()

    def fake_do_translate(_text, _rate_limit_params=None):
        nonlocal calls
        with lock:
            calls += 1
        time.sleep(0.25)
        return "t"

    monkeypatch.setattr(translator, "do_translate", fake_do_translate)
    barrier = Barrier(16)

    def task(_):
        barrier.wait()
        return translator.translate("same text")

    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(task, range(16)))
    assert results == ["t"] * 16
    assert calls == 1
