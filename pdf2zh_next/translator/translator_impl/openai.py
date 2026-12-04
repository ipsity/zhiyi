import logging
import random
import time
from contextvars import ContextVar
from email.utils import parsedate_to_datetime
from math import isfinite

import httpx
import openai
from babeldoc.utils.atomic_integer import AtomicInteger
from pdf2zh_next.config.model import SettingsModel
from pdf2zh_next.translator.base_rate_limiter import BaseRateLimiter
from pdf2zh_next.translator.base_translator import BaseTranslator
from pdf2zh_next.translator.document_checkpoint import DocumentCheckpoint
from pdf2zh_next.translator.document_checkpoint import batch_reply
from pdf2zh_next.translator.rate_limiter.adaptive import MAX_ADAPTIVE_REQUESTS
from pdf2zh_next.translator.rate_limiter.adaptive import AdaptiveLimiter

logger = logging.getLogger(__name__)

_MAX_ATTEMPTS = 8
_network_seconds = ContextVar("translation_network_seconds", default=0.0)
# False selects transport-level feedback; a desktop call supplies its usable
# item count once the batch response has been decoded.
_delivery = ContextVar("translation_delivery", default=False)
_token_feedback = ContextVar("translation_token_feedback", default=(0, False))
_RETRY_BUDGET_SECONDS = 240.0
_RETRYABLE_STATUS_CODES = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


class TranslationHTTPClient(httpx.Client):
    """Share admission across BabelDOC pools and OpenAI SDK retry attempts."""

    def __init__(self, admission: AdaptiveLimiter):
        super().__init__(
            limits=httpx.Limits(
                max_connections=None, max_keepalive_connections=admission.maximum
            )
        )
        self.admission = admission

    def send(self, request: httpx.Request, **kwargs) -> httpx.Response:
        admission = self.admission.acquire()
        response = None
        try:
            response = self._send_attempt(request, **kwargs)
            if reason := _terminal_response(response):
                self.admission.stop(reason)
            return response
        finally:
            status = response.status_code if response is not None else None
            deferred = _delivery.get() is not False
            sample = self.admission.release(
                admission,
                status=status,
                retry_after=_retry_after(response.headers)
                if status in _RETRYABLE_STATUS_CODES
                else None,
                defer_success=deferred,
            )
            if deferred:
                _delivery.set(sample)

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
        ),
    ):
        return True
    return (
        isinstance(error, openai.APIStatusError)
        and error.status_code in _RETRYABLE_STATUS_CODES
    )


def _terminal_response(response: httpx.Response) -> str | None:
    messages = {
        401: "API Key 无效，请检查密钥。",
        403: "服务拒绝访问，请检查 API Key 的权限。",
        404: "找不到接口或模型，请检查 Base URL 和模型名称。",
    }
    if response.status_code == 429:
        try:
            error = response.json().get("error")
            if isinstance(error, dict) and error.get("code") == "insufficient_quota":
                return "API 额度不足，请检查账户额度。"
        except (AttributeError, ValueError):
            pass
    return messages.get(response.status_code)


def _completion_tokens(usage, text: str) -> tuple[int, bool]:
    tokens = getattr(usage, "completion_tokens", None)
    if not tokens:
        total = getattr(usage, "total_tokens", None)
        prompt = getattr(usage, "prompt_tokens", None)
        if isinstance(total, int) and isinstance(prompt, int):
            tokens = total - prompt
    if isinstance(tokens, int) and tokens > 0:
        return tokens, False
    # Offline fallback for compatible APIs without Usage. CJK characters
    # generally need more tokens than the same number of ASCII characters.
    ascii_chars = sum(c.isascii() for c in text)
    return (
        (max(1, (ascii_chars + 3) // 4 + len(text) - ascii_chars), True)
        if text
        else (0, True)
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
    rate_limit_at_transport = True

    def __init__(
        self,
        settings: SettingsModel,
        rate_limiter: BaseRateLimiter | None,
        *,
        admission: AdaptiveLimiter | None = None,
    ):
        super().__init__(settings, rate_limiter)
        fixed = settings._fixed_translation_concurrency
        self.admission = admission or AdaptiveLimiter(
            fixed or MAX_ADAPTIVE_REQUESTS,
            fixed=fixed is not None,
        )
        self.checkpoint = (
            DocumentCheckpoint(settings._document_checkpoint)
            if settings._document_checkpoint
            else None
        )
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
            http_client=TranslationHTTPClient(self.admission),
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

    def _request(self, messages, options, *, batch: bool = False) -> str:
        standalone = _delivery.get() is False
        delivery_token = _delivery.set(None) if standalone else None
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                **options,
                messages=messages,
            )
            self._record_usage(response)
            choice = response.choices[0]
            message = self._remove_cot_content((choice.message.content or "").strip())
            truncated = getattr(choice, "finish_reason", None) == "length"
            if truncated:
                self.admission.count_truncation()
            tokens, estimated = _completion_tokens(
                getattr(response, "usage", None), message
            )
            if standalone:
                self.admission.record_result(
                    _delivery.get(),
                    tokens,
                    estimated=estimated,
                    accepted=float(bool(message) and not truncated),
                )
            else:
                _token_feedback.set((tokens, estimated))
            if truncated and not batch:
                raise ValueError("翻译服务返回了截断的单段译文")
            if truncated and standalone:
                return batch_reply(messages[-1]["content"], message)
            return message
        finally:
            if delivery_token is not None:
                _delivery.reset(delivery_token)

    def _call_with_retry(
        self,
        call,
        *,
        attempts: int = _MAX_ATTEMPTS,
        network_budget: float = _RETRY_BUDGET_SECONDS,
    ):
        _network_seconds.set(0.0)
        attempt = 0
        while True:
            attempt += 1
            self.admission.raise_if_stopped()
            try:
                return call()
            except Exception as error:
                self.admission.raise_if_stopped()
                if (
                    attempt >= attempts
                    or not _is_retryable(error)
                    or _network_seconds.get() >= network_budget
                ):
                    raise
                delay = _retry_delay(error, attempt)
                self.admission.count_retry()
                if isinstance(error, openai.RateLimitError) or (
                    isinstance(error, openai.APIStatusError)
                    and error.status_code in (408, 500, 502, 503, 504)
                    and _retry_after(error.response.headers) is not None
                ):
                    # The shared transport gate has already registered the cooldown.
                    continue
                logger.warning(
                    "Translation request failed (attempt %d/%d), retrying in %.2fs: %s",
                    attempt,
                    attempts,
                    delay,
                    type(error).__name__,
                )
                self.admission.wait_for_retry(delay)

    def do_translate(self, text, rate_limit_params: dict = None) -> str:
        options = self.options.copy()
        if (
            self.enable_json_mode
            and rate_limit_params
            and rate_limit_params.get("request_json_mode", False)
        ):
            options["response_format"] = {"type": "json_object"}
        return self._call_with_retry(lambda: self._request(self.prompt(text), options))

    def do_llm_translate(self, text, rate_limit_params: dict = None):
        if text is None:
            return None
        options = self.options.copy()
        batch = bool((rate_limit_params or {}).get("request_json_mode"))
        if self.enable_json_mode and batch:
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
                batch=batch,
            )

        if self.checkpoint is None:
            return self._call_with_retry(send)
        if batch:
            # Retry a quick transient failure once. If a whole batch has already
            # taken a long time, let BabelDOC retry its individual paragraphs.
            return self._call_with_retry(send, attempts=2, network_budget=20)
        self.admission.count_fallback()
        return self._call_with_retry(send, attempts=3)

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

        admission = self.admission
        token = _delivery.set(None)
        token_info = _token_feedback.set((0, False))

        def report(accepted):
            tokens, estimated = _token_feedback.get()
            admission.record_result(
                _delivery.get(), tokens, estimated=estimated, accepted=accepted
            )

        try:
            return self.checkpoint.translate(
                text,
                batch,
                fetch_reply,
                report,
            )
        finally:
            _token_feedback.reset(token_info)
            _delivery.reset(token)
