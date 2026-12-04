import logging
import random
import time
from contextlib import nullcontext
from contextvars import ContextVar
from email.utils import parsedate_to_datetime
from math import isfinite
from threading import BoundedSemaphore

import httpx
import openai
from babeldoc.utils.atomic_integer import AtomicInteger
from pdf2zh_next.config.model import SettingsModel
from pdf2zh_next.translator.base_rate_limiter import BaseRateLimiter
from pdf2zh_next.translator.base_translator import BaseTranslator
from pdf2zh_next.translator.document_checkpoint import DocumentCheckpoint
from pdf2zh_next.translator.rate_limiter.adaptive import MAX_ADAPTIVE_REQUESTS
from pdf2zh_next.translator.rate_limiter.adaptive import AdaptiveLimiter
from pdf2zh_next.translator.rate_limiter.qps_rate_limiter import QPSRateLimiter

logger = logging.getLogger(__name__)

_MAX_ATTEMPTS = 8
_network_seconds = ContextVar("translation_network_seconds", default=0.0)
# False selects transport-level feedback; a desktop call supplies its usable
# item count once the batch response has been decoded.
_delivery = ContextVar("translation_delivery", default=False)
_RETRY_BUDGET_SECONDS = 240.0
_RETRYABLE_STATUS_CODES = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


class TranslationHTTPClient(httpx.Client):
    """Share admission across BabelDOC pools and OpenAI SDK retry attempts."""

    def __init__(
        self, workers: int | None, limiter: QPSRateLimiter | None, *, adaptive: bool = False
    ):
        super().__init__(
            limits=httpx.Limits(max_connections=None, max_keepalive_connections=workers)
        )
        self.slots = (
            BoundedSemaphore(workers) if workers and workers > 0 else nullcontext()
        )
        self.limiter = limiter
        self.admission = (
            AdaptiveLimiter(min(MAX_ADAPTIVE_REQUESTS, workers or MAX_ADAPTIVE_REQUESTS),
                            limiter.max_qps if isinstance(limiter, QPSRateLimiter) else None)
            if adaptive
            else None
        )

    def send(self, request: httpx.Request, **kwargs) -> httpx.Response:
        if self.admission is not None:
            admission = self.admission.acquire()
            response = None
            try:
                response = self._send_attempt(request, **kwargs)
                return response
            finally:
                status = response.status_code if response is not None else None
                deferred = _delivery.get() is not False
                sample = self.admission.release(
                    admission,
                    status=status,
                    retry_after=_retry_after(response.headers) if status == 429 else None,
                    defer_success=deferred,
                )
                if deferred:
                    _delivery.set(sample)
        # Acquire concurrency first so waiting workers cannot bank QPS permits.
        with self.slots:
            if self.limiter is not None:
                self.limiter.wait()
            return self._send_attempt(request, **kwargs)

    def _send_attempt(self, request, **kwargs):
        started = time.monotonic()
        try:
            return super().send(request, **kwargs)
        finally:
            _network_seconds.set(_network_seconds.get() + (time.monotonic() - started))


def _is_retryable(error: Exception) -> bool:
    if isinstance(error, openai.RateLimitError) and error.code == "insufficient_quota":
        return False
    if isinstance(
        error,
        (
            openai.RateLimitError,
            openai.APITimeoutError,
            openai.APIConnectionError,
            openai.InternalServerError,
        ),
    ):
        return True
    return (
        isinstance(error, openai.APIStatusError)
        and error.status_code in _RETRYABLE_STATUS_CODES
    )


def _retry_after(headers: httpx.Headers) -> float | None:
    raw = headers.get("retry-after-ms")
    if raw:
        try:
            delay = float(raw) / 1000.0
            if isfinite(delay):
                return max(0.0, delay)
        except ValueError:
            pass
    raw = headers.get("retry-after")
    if not raw:
        return None
    try:
        delay = float(raw)
        return max(0.0, delay) if isfinite(delay) else None
    except ValueError:
        try:
            return max(0.0, parsedate_to_datetime(raw).timestamp() - time.time())
        except (ValueError, TypeError, OverflowError, OSError):
            return None


def _retry_delay(error: Exception, attempt: int) -> float:
    headers = getattr(getattr(error, "response", None), "headers", None)
    delay = _retry_after(headers) if headers is not None else None
    if delay is not None:
        return delay
    ceiling = min(0.5 * (2 ** (attempt - 1)), 8.0)
    return random.uniform(0.0, ceiling)  # noqa: S311 - retry jitter only


class OpenAITranslator(BaseTranslator):
    # https://github.com/openai/openai-python
    name = "openai"

    def __init__(
        self,
        settings: SettingsModel,
        rate_limiter: BaseRateLimiter,
    ):
        super().__init__(settings, rate_limiter)
        self._adaptive = settings.translation.adaptive_concurrency
        http_limiter = (
            rate_limiter
            if isinstance(rate_limiter, QPSRateLimiter)
            else None
        )
        self.rate_limit_at_transport = self._adaptive or http_limiter is not None
        self.checkpoint = (
            DocumentCheckpoint(settings._document_checkpoint) if settings._document_checkpoint else None
        )
        if self._adaptive and self.checkpoint is not None:
            # Desktop sessions use automatic pacing. The CLI keeps its QPS setting.
            http_limiter = None
        self._cooldown_limiter = http_limiter
        self.timeout = settings.translate_engine_settings.openai_timeout
        self.client = openai.OpenAI(
            base_url=settings.translate_engine_settings.openai_base_url,
            api_key=settings.translate_engine_settings.openai_api_key,
            timeout=(
                float(self.timeout)
                if self.timeout
                else httpx.Timeout(120.0, connect=10.0)
            ),
            # Transient failures are retried below with a shared 429 cooldown.
            max_retries=0,
            http_client=TranslationHTTPClient(
                settings.translation.pool_max_workers, http_limiter, adaptive=self._adaptive
            ),
        )
        self.options = {}
        self.temperature = settings.translate_engine_settings.openai_temperature
        self.reasoning_effort = (
            settings.translate_engine_settings.openai_reasoning_effort
        )
        self.send_temperature = (
            settings.translate_engine_settings.openai_send_temprature
        )
        self.send_reasoning_effort = (
            settings.translate_engine_settings.openai_send_reasoning_effort
        )
        self.extra_body = settings.translate_engine_settings._openai_extra_body

        if self.send_temperature and self.temperature:
            self.add_cache_impact_parameters("temperature", self.temperature)
            self.options["temperature"] = float(self.temperature)
        if self.send_reasoning_effort and self.reasoning_effort:
            self.add_cache_impact_parameters("reasoning_effort", self.reasoning_effort)
            self.options["reasoning_effort"] = self.reasoning_effort
        if self.extra_body:
            self.add_cache_impact_parameters("extra_body", self.extra_body)
            self.options["extra_body"] = self.extra_body

        self.model = settings.translate_engine_settings.openai_model
        self.add_cache_impact_parameters("model", self.model)
        self.add_cache_impact_parameters("prompt", self.prompt(""))
        self.token_count = AtomicInteger()
        self.prompt_token_count = AtomicInteger()
        self.completion_token_count = AtomicInteger()
        self.cache_hit_prompt_token_count = AtomicInteger()

        self.enable_json_mode = (
            settings.translate_engine_settings.openai_enable_json_mode
        )
        if self.enable_json_mode:
            self.add_cache_impact_parameters("enable_json_mode", self.enable_json_mode)

    def _record_usage(self, response) -> None:
        try:
            if hasattr(response, "usage") and response.usage:
                if hasattr(response.usage, "total_tokens"):
                    self.token_count.inc(response.usage.total_tokens)
                if hasattr(response.usage, "prompt_tokens"):
                    self.prompt_token_count.inc(response.usage.prompt_tokens)
                if hasattr(response.usage, "completion_tokens"):
                    self.completion_token_count.inc(response.usage.completion_tokens)
                if hasattr(response.usage, "prompt_cache_hit_tokens"):
                    self.cache_hit_prompt_token_count.inc(
                        response.usage.prompt_cache_hit_tokens
                    )
                elif hasattr(response.usage, "prompt_tokens_details") and hasattr(
                    response.usage.prompt_tokens_details, "cached_tokens"
                ):
                    self.cache_hit_prompt_token_count.inc(
                        response.usage.prompt_tokens_details.cached_tokens
                    )
        except Exception as e:
            logger.error(f"Error getting token usage: {e}")

    def _request(self, messages, options) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            **options,
            messages=messages,
        )
        self._record_usage(response)
        message = response.choices[0].message.content.strip()
        return self._remove_cot_content(message)

    def _call_with_retry(self, call):
        _network_seconds.set(0.0)
        attempt = 0
        while True:
            attempt += 1
            try:
                return call()
            except Exception as error:
                if (
                    attempt >= _MAX_ATTEMPTS
                    or not _is_retryable(error)
                    or _network_seconds.get() >= _RETRY_BUDGET_SECONDS
                ):
                    raise
                delay = _retry_delay(error, attempt)
                if self._adaptive and isinstance(error, openai.RateLimitError):
                    # The transport already closed admission before waking waiters.
                    continue
                limiter = self._cooldown_limiter
                if limiter is not None and isinstance(error, openai.RateLimitError):
                    # The transport gate pauses every worker for this delay.
                    limiter.report_rate_limited(delay)
                    logger.warning(
                        "Rate limited (attempt %d/%d); pausing all workers for %.2fs",
                        attempt,
                        _MAX_ATTEMPTS,
                        delay,
                    )
                    continue
                logger.warning(
                    "Translation request failed (attempt %d/%d), "
                    "retrying in %.2fs: %s",
                    attempt,
                    _MAX_ATTEMPTS,
                    delay,
                    error,
                )
                time.sleep(delay)

    def do_translate(self, text, rate_limit_params: dict = None) -> str:
        options = self.options.copy()
        if (
            self.enable_json_mode
            and rate_limit_params
            and rate_limit_params.get("request_json_mode", False)
        ):
            options["response_format"] = {"type": "json_object"}
        return self._call_with_retry(
            lambda: self._request(self.prompt(text), options)
        )

    def do_llm_translate(self, text, rate_limit_params: dict = None):
        if text is None:
            return None
        options = self.options.copy()
        if (
            self.enable_json_mode
            and rate_limit_params
            and rate_limit_params.get("request_json_mode", False)
        ):
            options["response_format"] = {"type": "json_object"}
        def send():
            return self._request(
                [
                    {
                        "role": "user",
                        "content": text,
                    },
                ],
                options,
            )

        # Native batch and single-item pools handle the first pass. Failed
        # singles are retried from their checkpoints after the other jobs drain.
        return send() if self.checkpoint else self._call_with_retry(send)

    def llm_translate(self, text, ignore_cache=False, rate_limit_params=None):
        fetch = super().llm_translate
        if self.checkpoint is None or text is None:
            return fetch(text, ignore_cache, rate_limit_params)
        batch = bool((rate_limit_params or {}).get("request_json_mode"))
        def fetch_reply(rejected):
            try:
                return fetch(text, ignore_cache or rejected, rate_limit_params)
            except Exception as error:
                if batch and _is_retryable(error):
                    # Replay the fallback plan without retrying a whole failed
                    # batch or putting its failure in the shared prompt cache.
                    return "[]"
                raise

        admission = self.client._client.admission
        token = _delivery.set(None)
        try:
            return self.checkpoint.translate(
                text, batch, fetch_reply,
                lambda units: admission.record_result(_delivery.get(), units),
            )
        finally:
            _delivery.reset(token)
