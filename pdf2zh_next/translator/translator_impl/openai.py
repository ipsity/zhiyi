import json
import logging
import random
import time
from contextvars import ContextVar
from email.utils import parsedate_to_datetime
from math import isfinite
from types import SimpleNamespace

import httpx
import openai
from babeldoc.utils.atomic_integer import AtomicInteger
from pdf2zh_next.config.model import SettingsModel
from pdf2zh_next.translator.base_rate_limiter import BaseRateLimiter
from pdf2zh_next.translator.base_translator import BaseTranslator
from pdf2zh_next.translator.document_checkpoint import DocumentCheckpoint
from pdf2zh_next.translator.document_checkpoint import batch_reply
from pdf2zh_next.translator.document_checkpoint import batch_reply_diagnostics
from pdf2zh_next.translator.document_checkpoint import batch_reply_with_diagnostics
from pdf2zh_next.translator.model_budget import SINGLE_INPUT
from pdf2zh_next.translator.model_budget import ModelBudget
from pdf2zh_next.translator.model_budget import compact_protected_reply_prompt
from pdf2zh_next.translator.model_budget import estimate_tokens
from pdf2zh_next.translator.model_budget import protected_repair
from pdf2zh_next.translator.model_budget import protected_repair_batch
from pdf2zh_next.translator.model_budget import restore_protected_batch
from pdf2zh_next.translator.model_budget import restore_protected_repair
from pdf2zh_next.translator.model_budget import split_single_prompt
from pdf2zh_next.translator.rate_limiter.adaptive import MAX_ADAPTIVE_REQUESTS
from pdf2zh_next.translator.rate_limiter.adaptive import AdaptiveLimiter

logger = logging.getLogger(__name__)

_MAX_ATTEMPTS = 3
_batch_input_tokens = ContextVar("translation_batch_input_tokens", default=None)
_scheduled_request = ContextVar("scheduled_translation_request", default=False)
# False selects transport-level success counting for non-translation calls.
# Translation calls report success after decoding usable output.
_delivery = ContextVar("translation_delivery", default=False)
_token_feedback = ContextVar("translation_token_feedback", default=(0, False))
_RETRYABLE_STATUS_CODES = frozenset({408, 409, 425, 429})


def _transport_error_kind(error):
    kinds = {
        httpx.ConnectTimeout: "connect_timeout",
        httpx.ReadTimeout: "read_timeout",
        httpx.WriteTimeout: "write_timeout",
        httpx.PoolTimeout: "pool_timeout",
        httpx.ConnectError: "connection_error",
        httpx.ReadError: "network_read_error",
        httpx.WriteError: "network_write_error",
        httpx.CloseError: "connection_close_error",
        httpx.ProxyError: "proxy_error",
        httpx.ProtocolError: "protocol_error",
        httpx.UnsupportedProtocol: "unsupported_protocol",
        httpx.TooManyRedirects: "too_many_redirects",
        httpx.DecodingError: "response_decoding_error",
    }
    return next(
        (kind for cls, kind in kinds.items() if isinstance(error, cls)),
        "transport_error",
    )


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
        if _scheduled_request.get():
            return self._send_attempt(request, **kwargs)
        admission = self.admission.acquire()
        response = None
        try:
            if (tokens := _batch_input_tokens.get()) is not None:
                self.admission.record_batch_request(tokens)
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
                track_result=deferred,
                rate_limit_kind=_published_rate_limit(response),
                retry_after=_retry_after(response.headers) if status == 429 else None,
            )
            if deferred:
                _delivery.set(sample)

    def _send_attempt(self, request, **kwargs):
        try:
            response = super().send(request, **kwargs)
        except httpx.RequestError as error:
            self.admission.record_request_error(_transport_error_kind(error))
            raise
        # LiteLLM's API-key request ceiling is a per-minute budget, as opposed
        # to its separately reported max_parallel_requests header.
        value = response.headers.get("x-ratelimit-api_key-limit-requests", "")
        if value.isascii() and value.isdecimal() and len(value) <= 10:
            limit = int(value)
            if limit > 0:
                self.admission.observe_request_limit(limit)
        if response.status_code >= 400:
            kind = _http_error_kind(response)
            if response.status_code == 429:
                response.extensions["zhiyi_rate_limit_kind"] = kind
            self.admission.record_request_error(
                kind,
                status=response.status_code,
                retry_after=_retry_after(response.headers),
            )
        return response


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
    return isinstance(error, openai.APIStatusError) and (
        error.status_code in _RETRYABLE_STATUS_CODES or 500 <= error.status_code < 600
    )


def _stream_failure_kind(error: openai.APIError) -> str | None:
    payload = error.body if isinstance(error.body, dict) else {"message": error.body}
    codes = {str(payload.get(key, "")).lower() for key in ("type", "code")}
    if codes & {"context_length_exceeded", "context_window_exceeded"}:
        return "stream_context_limit"
    message = str(payload.get("message", "")).lower()
    if codes & {
        "timeout",
        "request_timeout",
        "stream_timeout",
        "gateway_timeout",
    } or any(
        marker in message for marker in ("timed out", "timeout", "deadline exceeded")
    ):
        return "stream_generation_timeout"
    status = payload.get("status_code", payload.get("status"))
    if codes & {
        "server_error",
        "internal_server_error",
        "upstream_error",
        "overloaded_error",
    } or (isinstance(status, int) and 500 <= status < 600):
        return "stream_server_error"
    return None


def _error_payload(response: httpx.Response) -> dict:
    try:
        error = response.json().get("error")
    except (AttributeError, ValueError, httpx.ResponseNotRead):
        return {}
    return error if isinstance(error, dict) else {}


def _http_error_kind(response: httpx.Response) -> str:
    status = response.status_code
    if status in (400, 422, 429):
        error = _error_payload(response)
        codes = {str(error.get(key, "")).lower() for key in ("code", "type")}
        if status == 429:
            for kind, recognized in (
                ("quota_exhausted", {"insufficient_quota", "quota_exceeded"}),
                ("request_rate_limit", {"rpm_limit_exceeded", "requests_per_minute"}),
                ("token_rate_limit", {"tpm_limit_exceeded", "tokens_per_minute"}),
                (
                    "concurrency_limit",
                    {"concurrency_limit_exceeded", "too_many_concurrent_requests"},
                ),
            ):
                if codes & recognized:
                    return kind
            message = str(error.get("message", "")).lower()
            limit_type = message.partition("limit type: ")[2].partition(".")[0].strip()
            if limit_type in {"requests", "tokens", "max_parallel_requests"}:
                return {
                    "requests": "request_rate_limit",
                    "tokens": "token_rate_limit",
                    "max_parallel_requests": "concurrency_limit",
                }[limit_type]
            matches = [
                kind
                for marker, kind in (
                    ("requests per minute", "request_rate_limit"),
                    ("tokens per minute", "token_rate_limit"),
                    ("concurrent requests", "concurrency_limit"),
                )
                if marker in message
            ]
            if len(matches) == 1:
                return matches[0]
            return "rate_limit_unspecified"
        if codes & {"context_length_exceeded", "context_window_exceeded"}:
            return "context_length_exceeded"
        if codes & {"content_filter", "content_policy_violation"}:
            return "content_filtered"
        if codes & {
            "unsupported_parameter",
            "unknown_parameter",
            "unrecognized_request_argument",
        }:
            return "unsupported_parameter"
    return {
        400: "bad_request",
        401: "authentication_failed",
        402: "payment_required",
        403: "permission_denied",
        404: "endpoint_or_model_not_found",
        408: "http_request_timeout",
        409: "request_conflict",
        413: "request_too_large",
        415: "unsupported_media_type",
        422: "unprocessable_request",
        425: "request_too_early",
    }.get(status, "server_error" if status >= 500 else "other_http_error")


def _published_rate_limit(response: httpx.Response | None) -> str | None:
    if response is not None and response.status_code == 429:
        return response.extensions.get("zhiyi_rate_limit_kind") or _http_error_kind(
            response
        )
    return None


def _terminal_response(response: httpx.Response) -> str | None:
    messages = {
        401: "API Key 无效，请检查密钥。",
        403: "服务拒绝访问，请检查 API Key 的权限。",
        404: "找不到接口或模型，请检查 Base URL 和模型名称。",
    }
    if (
        response.status_code == 429
        and _error_payload(response).get("code") == "insufficient_quota"
    ):
        return "API 额度不足，请检查账户额度。"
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


def rejected_option(error: openai.BadRequestError, option: str) -> bool:
    if error.code in {
        "unsupported_parameter",
        "unknown_parameter",
        "unrecognized_request_argument",
    }:
        return error.param == option or option in str(error.body).lower()
    body = str(error.body).lower()
    return option in body and any(
        reason in body
        for reason in (
            "not supported",
            "unsupported",
            "unknown parameter",
            "unrecognized",
            "extra inputs",
            "unexpected keyword",
        )
    )


class TruncatedTranslationError(ValueError):
    pass


def _accepted_batch_source_tokens(prompt, reply, source_tokens):
    try:
        inputs = json.loads(prompt.split("## Here is the input:\n\n", 1)[1])
        sizes = {item["id"]: max(1, estimate_tokens(item["input"])) for item in inputs}
        total = sum(sizes.values())
        rows = json.loads(batch_reply(prompt, reply))
    except (IndexError, KeyError, ValueError, TypeError):
        return 0
    accepted = sum(sizes[row["id"]] for row in rows if row["output"] is not None)
    return max(1, round((source_tokens or total) * accepted / total)) if accepted else 0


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
        self.model_budget = (
            ModelBudget.for_endpoint(
                settings.translate_engine_settings.openai_base_url
                or "https://api.openai.com/v1",
                settings.translate_engine_settings.openai_model,
            )
            if settings._paragraph_report
            else None
        )
        detected = getattr(settings, "_checked_output_option", ())
        self._output_option = detected[0] if detected else "max_completion_tokens"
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
            # Transient failures are retried per task; healthy work keeps dispatching.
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
        self.model = settings.translate_engine_settings.openai_model
        self._document_streaming = (
            True
            if self.model_budget is not None
            and (
                self.client.base_url.host == "api.openai.com"
                or self.model == "gpt-5.6-luna"
            )
            else None
        )
        self._stream_usage = True
        suppress_thinking = (
            self.model_budget is not None
            and self.client.base_url.host == "api.llm.ustc.edu.cn"
            and self.model == "deepseek-flash-2"
        )
        if suppress_thinking:
            self.extra_body = {
                **(self.extra_body or {}),
                "thinking": {"type": "disabled"},
            }
            if self.checkpoint is not None:
                self.checkpoint.invalidate_empty_thinking_batches()

        if self.send_temperature and self.temperature:
            self.add_cache_impact_parameters("temperature", self.temperature)
            self.options["temperature"] = float(self.temperature)
        if (
            self.send_reasoning_effort
            and self.reasoning_effort
            and not suppress_thinking
        ):
            self.add_cache_impact_parameters("reasoning_effort", self.reasoning_effort)
            self.options["reasoning_effort"] = self.reasoning_effort
        if self.extra_body:
            self.add_cache_impact_parameters("extra_body", self.extra_body)
            self.options["extra_body"] = self.extra_body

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
        self.document_cache_scope = DocumentCheckpoint.key(
            json.dumps(
                [
                    str(self.client.base_url),
                    self.model,
                    self.options,
                    self.enable_json_mode,
                ],
                sort_keys=True,
            )
        )

    def _record_usage(self, response) -> None:
        try:
            if hasattr(response, "usage") and response.usage:
                reasoning = getattr(response.usage, "completion_tokens_details", None)
                self.admission.record_api_usage(
                    getattr(response.usage, "prompt_tokens", None),
                    getattr(reasoning, "reasoning_tokens", None),
                )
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

    def _request(
        self,
        messages,
        options,
        *,
        batch: bool = False,
        batch_tokens=None,
        output_tokens=None,
        source_tokens=0,
    ) -> str:
        standalone = _delivery.get() is False
        delivery_token = _delivery.set(None) if standalone else None
        batch_token = _batch_input_tokens.set(batch_tokens)
        option_attempts = 0
        try:
            while True:
                output_option = self._output_option
                params = (
                    {output_option: output_tokens}
                    if output_tokens and output_option
                    else {}
                )
                try:
                    response = self.client.chat.completions.create(
                        model=self.model,
                        **options,
                        messages=messages,
                        **params,
                    )
                    break
                except openai.BadRequestError as error:
                    if params and rejected_option(error, output_option):
                        self._output_option = (
                            "max_tokens"
                            if output_option == "max_completion_tokens"
                            else None
                        )
                    elif "response_format" in options and rejected_option(
                        error, "response_format"
                    ):
                        options = {
                            key: value
                            for key, value in options.items()
                            if key != "response_format"
                        }
                        self.enable_json_mode = False
                    else:
                        raise
                    self.admission.record_request_error("unsupported_request_option")
                    option_attempts += 1
                    if option_attempts >= _MAX_ATTEMPTS:
                        raise
            self._record_usage(response)
            if not response.choices:
                self.admission.record_request_error("missing_choices")
            choice = response.choices[0]
            message = self._remove_cot_content((choice.message.content or "").strip())
            self._record_output_issue(choice, message)
            truncated = getattr(choice, "finish_reason", None) == "length"
            if truncated:
                self.admission.count_truncation(batch=batch)
            if batch:
                self.admission.record_batch_reply_diagnostics(
                    batch_reply_diagnostics(messages[-1]["content"], message)
                )
            tokens, estimated = _completion_tokens(
                getattr(response, "usage", None), message
            )
            if standalone:
                accepted = float(bool(message.strip()) and not truncated)
                useful = round(source_tokens * accepted)
                if batch:
                    useful = _accepted_batch_source_tokens(
                        messages[-1]["content"], message, batch_tokens
                    )
                    if not useful:
                        accepted = 0
                self.admission.record_result(
                    _delivery.get(),
                    tokens,
                    estimated=estimated,
                    accepted=accepted,
                    source_tokens=useful,
                )
            else:
                _token_feedback.set((tokens, estimated))
            if truncated and not batch:
                raise TruncatedTranslationError("翻译服务返回了截断的单段译文")
            if truncated and standalone:
                return batch_reply(messages[-1]["content"], message)
            return message
        except (openai.APIResponseValidationError, json.JSONDecodeError):
            self.admission.record_request_error("invalid_api_response")
            raise
        finally:
            _batch_input_tokens.reset(batch_token)
            if delivery_token is not None:
                _delivery.reset(delivery_token)

    def _record_output_issue(self, choice, text: str) -> None:
        if choice is None:
            self.admission.record_request_error("missing_choices")
        elif getattr(choice, "finish_reason", None) == "content_filter" or getattr(
            choice.message, "refusal", None
        ):
            self.admission.record_request_error("model_refusal")
        elif not text.strip():
            self.admission.record_request_error("empty_response")

    def _call_with_retry(self, call):
        attempt = 0
        while True:
            self.admission.raise_if_stopped()
            try:
                return call()
            except Exception as error:
                self.admission.raise_if_stopped()
                if not _is_retryable(error):
                    raise
                self.admission.count_retry()
                if isinstance(error, openai.RateLimitError):
                    # The next HTTP attempt will re-enter shared admission.
                    continue
                headers = getattr(getattr(error, "response", None), "headers", None)
                retry_after = _retry_after(headers) if headers is not None else None
                base = min(60, 1 << min(attempt, 6))
                delay = max(
                    base * random.SystemRandom().uniform(0.8, 1.2), retry_after or 0
                )
                self.admission.wait_for_retry(delay)
                attempt += 1

    def do_translate(self, text, rate_limit_params: dict = None) -> str:
        options = self.options.copy()
        if (
            self.enable_json_mode
            and rate_limit_params
            and rate_limit_params.get("request_json_mode", False)
        ):
            options["response_format"] = {"type": "json_object"}
        return self._call_with_retry(
            lambda: self._request(
                self.prompt(text), options, source_tokens=estimate_tokens(text)
            )
        )

    def do_llm_translate(self, text, rate_limit_params: dict = None):
        if text is None:
            return None
        options = self.options.copy()
        rate_limit_params = rate_limit_params or {}
        batch = bool(rate_limit_params.get("request_json_mode"))
        if self.enable_json_mode and batch:
            options["response_format"] = {"type": "json_object"}

        budgets = rate_limit_params.get("output_token_budget")
        planned_output = (
            self.admission.batch_output_limit(*budgets) if budgets else None
        )

        def send(prompt=text, output_tokens=planned_output):
            return self._request(
                [
                    {
                        "role": "user",
                        "content": prompt,
                    },
                ],
                options,
                batch=batch,
                batch_tokens=rate_limit_params.get("paragraph_token_count")
                if batch
                else None,
                output_tokens=output_tokens,
                source_tokens=0
                if batch
                else estimate_tokens(prompt.split(SINGLE_INPUT, 1)[-1]),
            )

        return self._call_with_retry(send)

    def document_single_parts(self, prompt, split_after_truncation=False):
        budget = self.model_budget
        if budget is None:
            return [(prompt, None)]
        limit = (
            estimate_tokens(prompt.split(SINGLE_INPUT, 1)[-1]) // 2
            if split_after_truncation
            else None
        )
        return [
            (
                part,
                min(
                    budget.output_tokens,
                    budget.context_tokens - estimate_tokens(part) - 96,
                ),
            )
            for part in split_single_prompt(prompt, budget, max_input=limit)
        ]

    def document_repair_parts(self, prompt, attempt=1):
        if attempt < 3 and (repair := protected_repair(prompt, self.model_budget)):
            return [repair]
        if attempt == 0:
            return [
                (part, output, None)
                for part, output in self.document_single_parts(prompt)
            ]
        instruction = (
            "Return only the translated text. Preserve every formula and formatting "
            "placeholder exactly once, including its delimiters and ID.\n"
        )
        if attempt >= 2:
            instruction += (
                "The previous repair did not pass validation. Translate every "
                "natural-language sentence; do not copy source prose unchanged.\n"
            )
        if attempt >= 3:
            instruction += (
                "Before answering, verify that each placeholder appears exactly once "
                "and that the output is a complete translation.\n"
            )
        return [
            (part, output, None)
            for part, output in self.document_single_parts(instruction + "\n" + prompt)
        ]

    def document_repair_batch(self, prompts):
        return protected_repair_batch(prompts, self.model_budget)

    def document_cached(self, prompt, keys, batch):
        rows = (
            self.checkpoint.load_paragraphs(keys)
            if self.checkpoint
            else [(None, False)] * len(keys)
        )
        saved = self.checkpoint.read_batch(prompt) if self.checkpoint else None
        reply = saved[0] if saved else None
        if saved is None and not self.ignore_cache:
            reply = self.cache.get(f"document-v2:{self.document_cache_scope}\n{prompt}")
        if batch and reply is not None:
            reply = batch_reply(prompt, reply)
        return rows, reply

    def document_save(self, rows):
        if self.checkpoint and rows:
            self.checkpoint.save_paragraphs(rows)

    def document_save_placeholder_repairs(self, keys):
        if self.checkpoint and keys:
            self.checkpoint.save_placeholder_repairs(keys)

    def document_cache_reply(self, prompt, reply):
        if not self.ignore_cache and reply.strip():
            self.cache.set(f"document-v2:{self.document_cache_scope}\n{prompt}", reply)

    def _read_document_stream(self, response, permit):
        content_type = response.headers.get("Content-Type", "").split(";", 1)[0].lower()
        if content_type != "text/event-stream":
            # Some compatible gateways return a regular completion for stream=True.
            return json.loads(
                response.read(), object_hook=lambda row: SimpleNamespace(**row)
            ), None

        fragments = []
        usage = None
        finish_reason = None
        interruption = "transient"
        refusal = None
        saw_choice = False
        first = True
        try:
            for chunk in response.parse():
                self.admission.raise_if_stopped()
                self.admission.note_stream_frame(
                    time.monotonic() - permit.started if first else None
                )
                first = False
                usage = getattr(chunk, "usage", None) or usage
                if getattr(chunk, "choices", None):
                    choice = chunk.choices[0]
                    saw_choice = True
                    finish_reason = (
                        getattr(choice, "finish_reason", None) or finish_reason
                    )
                    delta = getattr(choice, "delta", None)
                    if part := getattr(delta, "content", None):
                        fragments.append(part)
                    refusal = getattr(delta, "refusal", None) or refusal
        except httpx.RequestError as error:
            self.admission.record_request_error(_transport_error_kind(error))
        except openai.APIConnectionError as error:
            self.admission.record_request_error(_transport_error_kind(error.__cause__))
        except openai.APIError as error:
            failure = _stream_failure_kind(error)
            if failure is None:
                raise
            self.admission.record_request_error(failure)
            if failure in {"stream_context_limit", "stream_generation_timeout"}:
                interruption = "context"
        choice = SimpleNamespace(
            finish_reason=finish_reason,
            message=SimpleNamespace(content="".join(fragments), refusal=refusal),
        )
        return SimpleNamespace(
            choices=[choice] if saw_choice else [], usage=usage
        ), interruption if finish_reason is None else None

    def document_request(
        self,
        prompt,
        source_tokens,
        output,
        batch,
        permit,
        *,
        repair_layout=None,
        repair_layouts=None,
    ):
        """Perform one HTTP attempt. Return retry and completeness signals to Rust."""
        native = _scheduled_request.set(True)
        batch_tokens = _batch_input_tokens.set(source_tokens if batch else None)
        status, headers = None, None
        rate_limit_kind, retry_after = None, None
        option = self._output_option
        options = self.options.copy()
        structured = batch or repair_layout is not None or repair_layouts is not None
        streaming = structured and self._document_streaming is True
        if self.enable_json_mode and structured:
            options["response_format"] = {"type": "json_object"}
        if output and option:
            options[option] = output
        try:
            self.admission.raise_if_stopped()
            if batch:
                self.admission.record_batch_request(source_tokens)
            else:
                self.admission.count_fallback()
            interruption = None
            wire_prompt = (
                compact_protected_reply_prompt(
                    prompt, json_mode="response_format" in options
                )
                if repair_layouts is not None
                else prompt
            )
            messages = [{"role": "user", "content": wire_prompt}]
            if streaming:
                if self._stream_usage:
                    options["stream_options"] = {"include_usage": True}
                with self.client.chat.completions.with_streaming_response.create(
                    model=self.model, messages=messages, stream=True, **options
                ) as response:
                    status, headers = response.status_code, response.headers
                    completion, interruption = self._read_document_stream(
                        response, permit
                    )
            else:
                response = self.client.chat.completions.with_raw_response.create(
                    model=self.model, messages=messages, **options
                )
                status, headers = response.status_code, response.headers
                completion = response.parse()
            if interruption is not None:
                status = None
            self._record_usage(completion)
            choices = getattr(completion, "choices", None)
            choice = choices[0] if choices else None
            text = self._remove_cot_content(
                (getattr(choice.message, "content", None) or "").strip()
                if choice
                else ""
            ).strip()
            if interruption is None:
                self._record_output_issue(choice, text)
            truncated = interruption is not None or (
                choice is not None and choice.finish_reason == "length"
            )
            if truncated:
                self.admission.count_truncation(batch=batch)
            tokens, estimate = _completion_tokens(
                getattr(completion, "usage", None), text
            )
            if batch or repair_layouts is not None:
                text, diagnostics = batch_reply_with_diagnostics(prompt, text)
                self.admission.record_batch_reply_diagnostics(diagnostics)
            if batch:
                if interruption and not any(row["output"] for row in json.loads(text)):
                    return interruption, "", None, False, 0, False
            elif repair_layouts is not None:
                restored = restore_protected_batch(
                    prompt, repair_layouts, json.loads(text)
                )
                if any(item is None for item in restored):
                    self.admission.record_request_error("invalid_protected_repair")
                if interruption and not any(restored):
                    return interruption, "", None, False, 0, False
                text = json.dumps(restored, ensure_ascii=False)
            elif repair_layout is not None:
                text = restore_protected_repair(
                    repair_layout, json.loads(batch_reply(prompt, text))
                )
                if not text:
                    self.admission.record_request_error("invalid_protected_repair")
                    if interruption:
                        return "transient", "", None, False, 0, False
                # Completeness is determined by the expected IDs, including on length responses.
                truncated = False
            elif text and SINGLE_INPUT in prompt:
                source = prompt.split(SINGLE_INPUT, 1)[1]
                text = (
                    source[: len(source) - len(source.lstrip())]
                    + text
                    + source[len(source.rstrip()) :]
                )
            if interruption is not None:
                self.admission.count_stream_recovery()
            return "ok", text, None, truncated, tokens, estimate
        except httpx.RequestError as error:
            self.admission.record_request_error(_transport_error_kind(error))
            status = None
            return "transient", "", None, False, 0, False
        except (openai.APIResponseValidationError, json.JSONDecodeError):
            self.admission.record_request_error("invalid_api_response")
            raise
        except openai.APIError as error:
            response = getattr(error, "response", None)
            status = response.status_code if response is not None else None
            headers = response.headers if response is not None else None
            if response is not None and (reason := _terminal_response(response)):
                self.admission.stop(reason)
                raise RuntimeError(reason) from None
            if isinstance(error, openai.BadRequestError):
                if "stream_options" in options and rejected_option(
                    error, "stream_options"
                ):
                    self._stream_usage = False
                    self.admission.record_request_error("unsupported_stream_usage")
                    return "option", "", None, False, 0, False
                if streaming and rejected_option(error, "stream"):
                    self._document_streaming = False
                    self.admission.record_request_error("unsupported_streaming")
                    return "option", "", None, False, 0, False
                if output and option and rejected_option(error, option):
                    self.admission.record_request_error("unsupported_output_limit")
                    if self._output_option == option:
                        self._output_option = (
                            "max_tokens" if option == "max_completion_tokens" else None
                        )
                    return "option", "", None, False, 0, False
                if "response_format" in options and rejected_option(
                    error, "response_format"
                ):
                    self.admission.record_request_error("unsupported_json_mode")
                    self.enable_json_mode = False
                    return "option", "", None, False, 0, False
                if str(error.code or "").lower() in {
                    "context_length_exceeded",
                    "context_window_exceeded",
                }:
                    return "context", "", None, False, 0, False
            if _is_retryable(error):
                if (
                    structured
                    and self._document_streaming is None
                    and isinstance(
                        error.__cause__,
                        (httpx.ReadError, httpx.ReadTimeout, httpx.RemoteProtocolError),
                    )
                ):
                    self._document_streaming = True
                retry_after = _retry_after(headers) if headers is not None else None
                rate_limit_kind = _published_rate_limit(response)
                return (
                    "throttle" if status == 429 else "transient",
                    "",
                    retry_after,
                    False,
                    0,
                    False,
                )
            raise RuntimeError(f"模型请求失败（HTTP {status}）") from None
        finally:
            self.admission.release(
                permit,
                status=status,
                track_result=True,
                rate_limit_kind=rate_limit_kind,
                retry_after=retry_after,
            )
            if not batch:
                self.admission.record_fallback_time(time.monotonic() - permit.started)
            _batch_input_tokens.reset(batch_tokens)
            _scheduled_request.reset(native)

    def llm_translate(self, text, ignore_cache=False, rate_limit_params=None):
        fetch = super().llm_translate
        if self.checkpoint is None or text is None:
            return fetch(text, ignore_cache, rate_limit_params)
        batch = bool((rate_limit_params or {}).get("request_json_mode"))
        planned_input = (rate_limit_params or {}).get("paragraph_token_count")
        accepted_source = 0

        def fetch_reply(rejected):
            nonlocal accepted_source
            try:
                reply = fetch(text, ignore_cache or rejected, rate_limit_params)
                if batch and _delivery.get() is not None:
                    accepted_source = _accepted_batch_source_tokens(
                        text, reply, planned_input
                    )
                return reply
            except Exception as error:
                if batch and _is_retryable(error):
                    # Replay the fallback plan without retrying a whole failed
                    # batch or putting its failure in the shared prompt cache.
                    return "[]"
                if isinstance(error, openai.APIError):
                    status = getattr(error, "status_code", None)
                    raise ValueError(
                        f"模型请求失败{f'（HTTP {status}）' if status else ''}"
                    ) from None
                raise

        admission = self.admission
        token = _delivery.set(None)
        token_info = _token_feedback.set((0, False))

        def report(accepted):
            tokens, estimated = _token_feedback.get()
            admission.record_result(
                _delivery.get(),
                tokens,
                estimated=estimated,
                accepted=accepted,
                source_tokens=accepted_source
                if batch
                else round(
                    accepted
                    * (
                        planned_input
                        or estimate_tokens(text.split(SINGLE_INPUT, 1)[-1])
                    )
                ),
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
