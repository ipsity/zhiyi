import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from threading import Event
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import openai
import pytest
from babeldoc.rust_run_context import PriorityServiceDispatcher
from openai import OpenAI
from pdf2zh_next.config.model import SettingsModel
from pdf2zh_next.config.model import TranslationSettings
from pdf2zh_next.config.translate_engine_model import OpenAISettings
from pdf2zh_next.high_level import _shared_document_run_context
from pdf2zh_next.translator.rate_limiter.adaptive import AdaptiveLimiter
from pdf2zh_next.translator.rate_limiter.qps_rate_limiter import QPSRateLimiter
from pdf2zh_next.translator.translator_impl.openai import OpenAITranslator
from pdf2zh_next.translator.translator_impl.openai import TranslationHTTPClient
from pdf2zh_next.translator.utils import get_term_translator
from pdf2zh_next.translator.utils import get_translator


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
    gate = AdaptiveLimiter(2, fixed=True)
    with (
        TranslationHTTPClient(gate) as client,
        TranslationHTTPClient(gate) as other,
        ThreadPoolExecutor(8) as pool,
    ):
        futures = [
            pool.submit((client if i % 2 else other).get, "https://test.invalid")
            for i in range(8)
        ]
        try:
            assert both_active.wait(5)
            assert gate.snapshot()["attempts"] == 2
        finally:
            release.set()
        assert all(f.result().status_code == 200 for f in futures)
    assert peak == 2
    assert gate.snapshot()["attempts"] == 8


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
    gate = AdaptiveLimiter(1, fixed=True)
    with OpenAI(api_key="test", http_client=TranslationHTTPClient(gate)) as sdk:
        assert sdk.models.list().data == []
    assert gate.snapshot()["attempts"] == 2


def _make_translator(*, adaptive=False, checkpoint=None) -> OpenAITranslator:
    settings = SettingsModel(
        translate_engine_settings=OpenAISettings(
            openai_base_url="https://test.invalid",
            openai_api_key="test",
            openai_model="test-model",
        ),
        translation=TranslationSettings(qps=64, pool_max_workers=4),
    )
    settings._document_checkpoint = checkpoint
    return OpenAITranslator(
        settings, None, admission=AdaptiveLimiter(4, fixed=not adaptive)
    )


def _completion(text: str = "译文"):
    return SimpleNamespace(
        usage=None,
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
    )


def test_waiters_do_not_reserve_future_qps_slots():
    limiter = QPSRateLimiter(20)
    limiter.wait()
    deadline = limiter.next_request_time

    def admit():
        limiter.wait()
        return time.monotonic()

    with ThreadPoolExecutor(4) as pool:
        arrivals = sorted(
            future.result(timeout=2)
            for future in [pool.submit(admit) for _ in range(4)]
        )
    assert arrivals[0] >= deadline
    assert all(
        right - left >= 0.04
        for left, right in zip(arrivals, arrivals[1:], strict=False)
    )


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
    with (
        TranslationHTTPClient(AdaptiveLimiter(8)) as client,
        ThreadPoolExecutor(16) as pool,
    ):
        assert client.admission.limit == 2
        for response in pool.map(client.get, ["https://test.invalid"] * 64):
            assert response.status_code == 200
        assert client.admission.limit == 8
    assert 4 < peak <= 8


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


def test_legacy_qps_does_not_change_supply_and_same_target_shares_budget(monkeypatch):
    engine = OpenAISettings(
        openai_base_url="https://test.invalid/v1",
        openai_api_key="test",
        openai_model="test",
    )
    settings = SettingsModel(
        translate_engine_settings=engine,
        term_extraction_engine_settings=engine.model_copy(
            update={
                "openai_base_url": "https://test.invalid/v1/",
                "openai_temperature": "0.2",
            }
        ),
        translation=TranslationSettings(
            qps=4, pool_max_workers=4, term_qps=1, term_pool_max_workers=1
        ),
    )
    check = Mock()
    monkeypatch.setattr(OpenAITranslator, "translate", check)
    main = get_translator(settings)
    term = get_term_translator(settings, main)
    assert term is not main
    with main.client, term.client:
        assert main.admission is term.admission
        assert (
            settings.translation.pool_max_workers
            == settings.translation.term_pool_max_workers
            == 32
        )
        check.assert_called_once()


def test_native_dispatchers_share_one_executor(monkeypatch):
    gate = AdaptiveLimiter(8, fixed=True)
    config = SimpleNamespace(translator=SimpleNamespace(admission=gate))
    a, b = (PriorityServiceDispatcher(None, gate.maximum) for _ in range(2))
    unused = b.pool
    context = SimpleNamespace(dispatcher_a=a, dispatcher_b=b)
    active = Event()
    release = Event()
    counts = {"a": 0, "b": 0}
    lock = Lock()
    finished = []

    def send(_client, request, **_kwargs):
        with lock:
            counts[request.url.path.lstrip("/")] += 1
            if sum(counts.values()) == 8:
                active.set()
        assert release.wait(5)
        return httpx.Response(200, request=request)

    monkeypatch.setattr(
        "pdf2zh_next.high_level._babeldoc_run_context", lambda _: context
    )
    monkeypatch.setattr(httpx.Client, "send", send)
    try:
        assert _shared_document_run_context(config) is context
        assert a.pool.dispatch is b.pool.dispatch
        with pytest.raises(RuntimeError, match="shutdown"):
            unused.submit(lambda: None)
        with TranslationHTTPClient(gate) as client:
            a.service = b.service = client
            for i in range(16):
                pool, name = (a, "a") if i % 2 else (b, "b")
                pool.submit(
                    "get", (f"https://test.invalid/{name}",), None, finished.append
                )
            try:
                assert active.wait(5)
                assert counts["a"] > 0 and counts["b"] > 0
                assert sum(counts.values()) == 8
            finally:
                release.set()
            b.close()
            assert len(finished) == 16
            assert all(f.result().status_code == 200 for f in finished)
        assert gate.snapshot()["peak_in_flight"] == 8
        assert gate.snapshot()["peak_workers_running"] <= 8
    finally:
        release.set()
        b.close()
        a.close()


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


def test_cancel_unblocks_admission_and_retry_waits():
    gate = AdaptiveLimiter(1, fixed=True)
    active = gate.acquire()
    with ThreadPoolExecutor(2) as pool:
        queued = pool.submit(gate.acquire)
        backing_off = pool.submit(gate.wait_for_retry, 60)
        gate.stop("cancelled")
        for future in (queued, backing_off):
            with pytest.raises(RuntimeError, match="cancelled"):
                future.result(timeout=2)
    gate.release(active, status=200)
    assert gate.snapshot()["in_flight"] == 0


def test_shared_fixed_limit_cooldown_does_not_resize():
    gate = AdaptiveLimiter(8, fixed=True)
    gate.release(gate.acquire(), status=429, retry_after=2)
    stats = gate.snapshot()
    assert stats["limit"] == stats["capacity"] == 8
    assert stats["http_429"] == 1
    assert stats["cooldown_seconds"] in (1, 2)


def test_quota_error_stops_queued_calls_without_retry(monkeypatch, tmp_path):
    tr = _make_translator(adaptive=True, checkpoint=tmp_path / "run.sqlite")
    calls = 0

    def send(_client, request, **_kwargs):
        nonlocal calls
        calls += 1
        return httpx.Response(
            429, request=request, json={"error": {"code": "insufficient_quota"}}
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    with tr.client:
        for text in ("first", "second"):
            with pytest.raises(RuntimeError, match="额度不足"):
                tr.llm_translate(text, ignore_cache=True)
    assert calls == 1
    assert tr.admission.snapshot()["retries"] == 0


def test_checkpoint_retry_and_usage_or_estimation(monkeypatch, tmp_path):
    tr = _make_translator(adaptive=True, checkpoint=tmp_path / "run.sqlite")
    responses = iter((503, 200, 200))

    def send(_client, request, **_kwargs):
        status = next(responses)
        if status == 503:
            return httpx.Response(
                status, request=request, headers={"retry-after-ms": "1"}
            )
        payload = {"choices": [{"message": {"content": "译文"}}]}
        if "first" in request.content.decode():
            payload["usage"] = {
                "prompt_tokens": 100,
                "completion_tokens": 17,
                "total_tokens": 117,
            }
        return httpx.Response(status, request=request, json=payload)

    monkeypatch.setattr(httpx.Client, "send", send)
    with tr.client:
        assert tr.llm_translate("first", True) == "译文"
        assert tr.llm_translate("second", True) == "译文"
        assert tr.llm_translate("first", True) == "译文"
    metrics = tr.admission.snapshot()
    assert metrics["attempts"] == 3
    assert metrics["retries"] == metrics["http_5xx"] == 1
    assert metrics["completion_tokens"] == 19
    assert metrics["estimated_completion_tokens"] == 2
    assert metrics["fallback_requests"] == 2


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
