import json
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
from openai import OpenAI
from pdf2zh_next.config.model import SettingsModel
from pdf2zh_next.config.model import TranslationSettings
from pdf2zh_next.config.translate_engine_model import OpenAISettings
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


def _make_translator(
    *, adaptive=False, checkpoint=None, admission=None
) -> OpenAITranslator:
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
        settings, None, admission=admission or AdaptiveLimiter(4, fixed=not adaptive)
    )


def _completion(text: str = "译文"):
    return SimpleNamespace(
        usage=None,
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
    )


@pytest.mark.parametrize(
    ("base_url", "model", "disabled"),
    [
        ("https://api.llm.ustc.edu.cn/v1", "deepseek-flash-2", True),
        ("https://api.llm.ustc.edu.cn/v1", "other-model", False),
        ("https://test.invalid/v1", "deepseek-flash-2", False),
    ],
)
def test_desktop_thinking_option_is_scoped_to_verified_profile(
    monkeypatch, tmp_path, base_url, model, disabled
):
    settings = SettingsModel(
        translate_engine_settings=OpenAISettings(
            openai_base_url=base_url,
            openai_api_key="test",
            openai_model=model,
            openai_reasoning_effort="high",
            openai_send_reasoning_effort=True,
        ),
    )
    settings._paragraph_report = tmp_path / "tracking.json"
    settings.translate_engine_settings._openai_extra_body = {"custom": True}
    bodies = []

    def send(_client, request, **_kwargs):
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200, request=request, json={"choices": [{"message": {"content": "译文"}}]}
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    translator = OpenAITranslator(settings, None)
    with translator.client:
        assert translator.do_llm_translate("source") == "译文"

    [body] = bodies
    assert body["custom"] is True
    assert settings.translate_engine_settings._openai_extra_body == {"custom": True}
    assert body.get("thinking") == ({"type": "disabled"} if disabled else None)
    assert body.get("reasoning_effort") == (None if disabled else "high")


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


def test_startup_saturates_four_slots_without_a_probe(monkeypatch):
    started = Barrier(4)
    release = Event()

    def send(_client, request, **_kwargs):
        started.wait(timeout=5)
        assert release.wait(5)
        return httpx.Response(200, request=request)

    monkeypatch.setattr(httpx.Client, "send", send)
    with (
        TranslationHTTPClient(AdaptiveLimiter()) as client,
        ThreadPoolExecutor(4) as pool,
    ):
        assert client.admission.limit == 4
        responses = [pool.submit(client.get, "https://test.invalid") for _ in range(4)]
        try:
            deadline = time.monotonic() + 2
            while client.admission.snapshot()["in_flight"] < 4:
                assert time.monotonic() < deadline
                time.sleep(0.005)
            assert client.admission.snapshot()["limit_changes"] == []
        finally:
            release.set()
        assert all(future.result(timeout=5).status_code == 200 for future in responses)


def test_continuous_dispatch_without_minute_limits(monkeypatch):
    _manual_clock(monkeypatch)
    gate = AdaptiveLimiter()
    for _ in range(200):
        permit, delay = gate.try_start(100000)
        assert permit is not None and delay == 0
        gate.release(permit, status=200, reserved_tokens=100000)


def _manual_clock(monkeypatch):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(
        "pdf2zh_next.translator.rate_limiter.adaptive.time",
        SimpleNamespace(monotonic=lambda: clock.now),
    )
    return clock


def test_aimd_growth_requires_success_count_and_backlog():
    limiter = AdaptiveLimiter()
    for _ in range(8):
        limiter.release(limiter.acquire(), status=200)
    assert limiter.limit == 4

    # A newly busy queue can use the success count already gathered at this limit.
    limiter.dispatch_state(20, 0)
    for _ in range(4):
        limiter.release(limiter.acquire(), status=200)
    assert limiter.limit == 5
    for current in range(5, 32):
        for _ in range(current):
            limiter.release(limiter.acquire(), status=200)
            assert limiter.limit == current
        assert limiter.limit == current + 1
    assert limiter.limit == 32


def test_request_scope_429_does_not_reduce_global_concurrency():
    limiter = AdaptiveLimiter()
    limiter.dispatch_state(10, 0)
    for _ in range(4):
        limiter.release(limiter.acquire(), status=200)
    assert limiter.limit == 5

    limiter.release(
        limiter.acquire(), status=429, retry_after=60, rate_limit_scope="request"
    )
    stats = limiter.snapshot()
    assert stats["limit"] == 5
    assert stats["http_429"] == 1
    assert stats["http_429_request_scope"] == 1
    assert stats["http_429_shared_scope"] == 0
    assert stats["consecutive_429"] == 0
    assert stats["cooldown_seconds"] == 0


def test_429_returns_to_last_stable_concurrency(monkeypatch):
    clock = _manual_clock(monkeypatch)
    limiter = AdaptiveLimiter()
    limiter.dispatch_state(10, 0)
    for _ in range(4):
        limiter.release(limiter.acquire(), status=200)
    assert limiter.limit == 5
    limiter.release(
        limiter.acquire(), status=429, retry_after=60, rate_limit_scope="model"
    )
    assert limiter.limit == 4
    assert limiter.snapshot()["cooldown_seconds"] == 60
    assert limiter.try_start(1)[0] is None
    clock.now = 60
    assert limiter.try_start(1)[0] is not None


def test_recovered_success_resets_streak_and_counts_toward_growth(monkeypatch):
    clock = _manual_clock(monkeypatch)
    limiter = AdaptiveLimiter()
    limiter.dispatch_state(10, 0)
    bad, in_flight = limiter.acquire(), limiter.acquire()
    limiter.release(bad, status=429, rate_limit_scope="model")
    limiter.release(in_flight, status=200)
    assert limiter.limit == 3
    assert limiter.snapshot()["consecutive_429"] == 1
    assert limiter.snapshot()["cooldown_seconds"] == 1

    clock.now = 1
    limiter.release(limiter.acquire(), status=200)
    assert limiter.snapshot()["consecutive_429"] == 0
    limiter.release(limiter.acquire(), status=200)
    assert limiter.limit == 3
    limiter.release(limiter.acquire(), status=200)
    assert limiter.limit == 4
    limiter.release(limiter.acquire(), status=429, rate_limit_scope="model")
    assert limiter.limit == 3
    assert limiter.snapshot()["cooldown_seconds"] == 1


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


def test_adaptive_retry_allows_other_senders_and_recovers(monkeypatch):
    barrier = Barrier(4)
    lock = Lock()
    rejected = []
    started = []
    translator = _make_translator(adaptive=True)

    def send(_client, request, **_kwargs):
        with lock:
            started.append(time.monotonic())
            number = len(started)
        if number <= 4:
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
        assert 3 <= translator.client._client.admission.limit <= 32
    assert len(started) == 20
    assert started[4] >= max(rejected) + 0.34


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
    gate.release(gate.acquire(), status=429, retry_after=2, rate_limit_scope="model")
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


def test_retry_after_can_exceed_the_default_eight_second_cap(monkeypatch):
    clock = _manual_clock(monkeypatch)
    gate = AdaptiveLimiter()

    def send(_client, request, **_kwargs):
        return httpx.Response(
            429,
            request=request,
            headers={"Retry-After": "12", "x-ratelimit-scope": "model"},
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    with TranslationHTTPClient(gate) as client:
        assert client.get("https://test.invalid").status_code == 429
    assert gate.limit == 3
    assert gate.snapshot()["cooldown_seconds"] == 12
    clock.now = 11.99
    assert gate.try_start(1)[0] is None
    clock.now = 12
    assert all(gate.try_start(1)[0] is not None for _ in range(3))


def test_quota_headers_gate_admission_until_reset(monkeypatch):
    clock = _manual_clock(monkeypatch)
    gate = AdaptiveLimiter()
    gate.release(
        gate.acquire(),
        status=429,
        retry_after=1,
        rate_limit_scope="model",
        quota_headers={
            "x-ratelimit-limit-tokens": "100",
            "x-ratelimit-remaining-tokens": "0",
            "x-ratelimit-reset-tokens": "5s",
        },
    )
    assert gate.snapshot()["cooldown_seconds"] == 1
    clock.now = 1
    assert gate.snapshot()["cooldown_seconds"] == 0
    assert gate.try_start(1)[0] is None
    assert gate.snapshot()["quota_wait_seconds"] == 4
    clock.now = 5
    assert gate.try_start(1)[0] is not None


@pytest.mark.parametrize("error_kind", ["server", "timeout"])
def test_transient_error_retries_until_success_after_more_than_three_attempts(
    monkeypatch, error_kind
):
    translator = _make_translator(adaptive=True)
    calls = []
    delays = []

    def send(_client, request, **_kwargs):
        calls.append(request)
        if len(calls) <= 4:
            if error_kind == "timeout":
                raise httpx.ReadTimeout("test timeout", request=request)
            return httpx.Response(
                503, request=request, json={"error": {"message": "busy"}}
            )
        return httpx.Response(
            200, request=request, json={"choices": [{"message": {"content": "译文"}}]}
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    monkeypatch.setattr(
        "pdf2zh_next.translator.translator_impl.openai.random.SystemRandom.uniform",
        lambda *_args: 1.0,
    )
    monkeypatch.setattr(translator.admission, "wait_for_retry", delays.append)
    with translator.client:
        assert translator.translate("transient-error-test", ignore_cache=True) == "译文"
    assert len(calls) == 5
    assert delays == [1, 2, 4, 8]
    stats = translator.admission.snapshot()
    assert 1 <= stats["limit"] <= 4
    assert stats["retries"] == 4
    assert stats["cooldown_seconds"] == 0


@pytest.mark.parametrize("status", [429, 503])
def test_local_retry_does_not_hold_the_http_slot_or_stop_dispatch(monkeypatch, status):
    translator = _make_translator(adaptive=True)
    gate = translator.admission
    retry_waiting, release = Event(), Event()
    seen = set()

    def pause(delay):
        assert 0.8 <= delay <= 1.2
        retry_waiting.set()
        assert release.wait(3)

    def send(_client, request, **_kwargs):
        body = request.content
        if b"will-retry" in body and b"will-retry" not in seen:
            seen.add(b"will-retry")
            return httpx.Response(
                status, request=request, json={"error": {"message": "busy"}}
            )
        return httpx.Response(
            200, request=request, json={"choices": [{"message": {"content": "译文"}}]}
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    monkeypatch.setattr(
        "pdf2zh_next.translator.translator_impl.openai.random.SystemRandom.uniform",
        lambda *_args: 1.0,
    )
    monkeypatch.setattr(gate, "wait_for_retry", pause)
    with translator.client, ThreadPoolExecutor(2) as executor:
        try:
            failed = executor.submit(translator.translate, "will-retry", True)
            assert retry_waiting.wait(3)
            assert gate.snapshot()["in_flight"] == 0
            healthy = executor.submit(translator.translate, "other-work", True)
            assert healthy.result(timeout=3) == "译文"
            assert not failed.done()
        finally:
            release.set()
        assert failed.result(timeout=3) == "译文"
    assert gate.snapshot()["attempts"] == 3


def test_same_wave_429_only_penalizes_once(monkeypatch):
    _manual_clock(monkeypatch)
    gate = AdaptiveLimiter()
    permits = [gate.acquire() for _ in range(4)]
    for permit in permits:
        gate.release(permit, status=429, rate_limit_scope="model")
    assert gate.limit == 3
    assert gate.snapshot()["http_429"] == 4
    assert gate.snapshot()["consecutive_429"] == 1


def test_unscoped_429_burst_is_promoted_to_shared_cooldown(monkeypatch):
    clock = _manual_clock(monkeypatch)
    gate = AdaptiveLimiter()
    permits = [gate.acquire() for _ in range(3)]
    for permit in permits:
        gate.release(permit, status=429, retry_after=5, rate_limit_scope="request")
    stats = gate.snapshot()
    assert stats["http_429_request_scope"] == 3
    assert stats["http_429_inferred_shared"] == 1
    assert stats["cooldown_seconds"] == 5
    assert gate.limit == 3
    clock.now = 5
    assert gate.try_start(1)[0] is not None


def test_quota_window_reserves_in_flight_token_cost(monkeypatch):
    clock = _manual_clock(monkeypatch)
    gate = AdaptiveLimiter()
    gate.release(
        gate.acquire(),
        status=200,
        quota_headers={
            "x-ratelimit-limit-tokens": "100",
            "x-ratelimit-remaining-tokens": "100",
            "x-ratelimit-reset-tokens": "60s",
        },
    )
    first, delay = gate.try_start(60)
    assert first is not None and delay == 0
    second, delay = gate.try_start(50)
    assert second is None and delay == 60
    gate.release(first, status=200, reserved_tokens=60)
    assert gate.snapshot()["quota_remaining"]["tokens"] == 40
    second, delay = gate.try_start(50)
    assert second is None and delay == 60
    clock.now = 60
    second, delay = gate.try_start(50)
    assert second is not None and delay == 0


def test_request_larger_than_provider_token_window_is_rejected_for_splitting(monkeypatch):
    _manual_clock(monkeypatch)
    gate = AdaptiveLimiter()
    gate.release(
        gate.acquire(),
        status=200,
        quota_headers={
            "x-ratelimit-limit-tokens": "100",
            "x-ratelimit-remaining-tokens": "100",
            "x-ratelimit-reset-tokens": "60s",
        },
    )
    with pytest.raises(ValueError, match="exceeding the provider"):
        gate.try_start(101)


def test_server_error_burst_opens_a_model_circuit(monkeypatch):
    clock = _manual_clock(monkeypatch)
    gate = AdaptiveLimiter()
    permits = [gate.acquire() for _ in range(3)]
    for permit in permits:
        gate.release(permit, status=503)
    stats = gate.snapshot()
    assert stats["http_5xx"] == 3
    assert stats["limit"] == 3
    assert stats["cooldown_seconds"] == 1
    assert gate.try_start(1)[0] is None
    clock.now = 1
    assert gate.try_start(1)[0] is not None


def test_success_quota_headers_reserve_the_exhausted_window(monkeypatch):
    clock = _manual_clock(monkeypatch)
    gate = AdaptiveLimiter()
    gate.release(
        gate.acquire(),
        status=200,
        quota_headers={
            "x-ratelimit-limit-tokens": "10",
            "x-ratelimit-remaining-tokens": "0",
            "x-ratelimit-reset-tokens": "60s",
        },
    )
    assert gate.try_start(1)[0] is None
    clock.now = 60
    assert gate.try_start(1)[0] is not None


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


def test_shared_cooldown_does_not_block_another_target(monkeypatch):
    clock = _manual_clock(monkeypatch)
    first, other = AdaptiveLimiter(), AdaptiveLimiter()
    first.release(first.acquire(), status=429, retry_after=60, rate_limit_scope="model")
    assert first.try_start(1)[0] is None
    assert other.try_start(1)[0] is not None
    clock.now = 60
    assert first.try_start(1)[0] is not None


@pytest.mark.parametrize("scope", ["model", "api-key", "account"])
def test_explicit_scope_isolated_by_target(monkeypatch, scope):
    clock = _manual_clock(monkeypatch)
    gates = [AdaptiveLimiter() for _ in range(4)]
    for gate, key, model in zip(
        gates, ["a", "a", "a", "b"], ["m", "m", "n", "m"], strict=True
    ):
        gate.configure_target("https://provider.test/v1", key, model)
    gates[0].release(
        gates[0].acquire(), status=429, retry_after=60, rate_limit_scope=scope
    )
    assert gates[1].try_start(1)[0] is None
    assert (gates[2].try_start(1)[0] is None) == (scope != "model")
    assert gates[3].try_start(1)[0] is not None
    clock.now = 60
    assert gates[1].try_start(1)[0] is not None


def test_retry_scope_requires_explicit_metadata_and_logs_raw_header(caplog):
    from pdf2zh_next.translator.translator_impl.openai import _rate_limit_scope

    headers = httpx.Headers(
        {
            "Retry-After": "60",
            "x-ratelimit-remaining-requests": "0",
        }
    )
    assert _rate_limit_scope(429, headers) == "request"
    assert "retry_after_raw='60'" in caplog.text
    assert "retry_after_seconds=60.0" in caplog.text
    assert "reason=unconfirmed-scope" in caplog.text
    assert "cooldown_scope=request" in caplog.text
    headers["x-ratelimit-scope"] = "model"
    assert _rate_limit_scope(429, headers) == "model"
    headers["x-ratelimit-scope"] = "request"
    assert _rate_limit_scope(429, headers) == "request-explicit"
    headers["x-ratelimit-scope"] = "unknown"
    assert _rate_limit_scope(429, headers) == "request"
