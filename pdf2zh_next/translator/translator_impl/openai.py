import json
import logging
import random
import re
import time
from contextvars import ContextVar
from email.utils import parsedate_to_datetime
from math import isfinite
from time import perf_counter

import httpx
import openai
from babeldoc.utils.atomic_integer import AtomicInteger
from pdf2zh_next.config.model import SettingsModel
from pdf2zh_next.translator.base_rate_limiter import BaseRateLimiter
from pdf2zh_next.translator.base_translator import BaseTranslator
from pdf2zh_next.translator.document_checkpoint import DocumentCheckpoint
from pdf2zh_next.translator.document_checkpoint import batch_reply
from pdf2zh_next.translator.model_budget import SINGLE_INPUT
from pdf2zh_next.translator.model_budget import BatchSizing
from pdf2zh_next.translator.model_budget import ModelBudget
from pdf2zh_next.translator.model_budget import estimate_tokens
from pdf2zh_next.translator.model_budget import optional_limit
from pdf2zh_next.translator.model_budget import split_single_prompt
from pdf2zh_next.translator.rate_limiter.adaptive import MAX_ADAPTIVE_REQUESTS
from pdf2zh_next.translator.rate_limiter.adaptive import AdaptiveLimiter

logger = logging.getLogger(__name__)

_MAX_ATTEMPTS = 8
_network_seconds = ContextVar("translation_network_seconds", default=0.0)
_batch_input_tokens = ContextVar("translation_batch_input_tokens", default=None)
_quota_tokens = ContextVar("translation_quota_tokens", default=1)
_retry_deadline = ContextVar("translation_retry_deadline", default=None)
_batch_truncated = ContextVar("translation_batch_truncated", default=False)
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
        reserved = _quota_tokens.get()
        admission = self.admission.acquire(
            reserved, retry_deadline=_retry_deadline.get()
        )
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
                retry_after=_retry_after(response.headers)
                if status in _RETRYABLE_STATUS_CODES
                else None,
                defer_success=deferred,
                quota_headers=response.headers if response is not None else None,
                rate_limit_cause=_rate_limit_cause(response) if status == 429 else None,
                reserved_tokens=reserved,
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


def _rate_limit_cause(response: httpx.Response) -> str:
    try:
        body = response.json()
        error = body.get("error", body) if isinstance(body, dict) else {}
    except ValueError:
        error = {}
    if isinstance(error, dict):
        code = " ".join(str(error.get(key, "")) for key in ("code", "type", "param"))
        detail = re.sub(
            r"[^a-z0-9]+", " ", f"{code} {error.get('message', '')}".lower()
        )
        if re.search(r"\b(concurren\w*|simultaneous)\b", detail):
            return "concurrency"
        if re.search(r"\b(tpm|tokens? per minute|token rate limit)\b", detail):
            return "tpm"
        if re.search(r"\b(rpm|requests? per minute|request rate limit)\b", detail):
            return "rpm"
        if re.search(r"\b(overload\w*|server busy|service unavailable)\b", detail):
            return "server"
        if error.get("type") in ("requests", "tokens"):
            return "rpm" if error["type"] == "requests" else "tpm"
    if any(
        response.headers.get(f"x-ratelimit-remaining-{name}", "").strip() == "0"
        for name in ("tokens", "project-tokens")
    ):
        return "tpm"
    if response.headers.get("x-ratelimit-remaining-requests", "").strip() == "0":
        return "rpm"
    return "unknown"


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


def _request_tokens(messages, output_tokens):
    return sum(estimate_tokens(message["content"]) for message in messages) + (
        output_tokens or 256
    )


def _batch_groups(prompt, target):
    prefix, separator, payload = prompt.partition("## Here is the input:\n\n")
    items = json.loads(payload)
    sizes = {item["id"]: max(1, estimate_tokens(item["input"])) for item in items}
    total = sum(sizes.values())
    target = target or total
    groups, group, used = [], [], 0
    for item in items:
        size = sizes[item["id"]]
        if group and used + size > target:
            groups.append(group)
            group, used = [], 0
        group.append(item)
        used += size
    if group:
        groups.append(group)
    return prefix + separator, items, sizes, total, groups


def _batch_request(prompt, prefix, group, count, weight, total, budgets):
    text = (
        prompt
        if len(group) == count
        else prefix + json.dumps(group, ensure_ascii=False)
    )
    output_cap = budgets and min(
        budgets[1], max(256, round(budgets[0] * weight / total))
    )
    return text, output_cap


def _accepted_batch_source_tokens(prompt, reply, source_tokens):
    try:
        _, _, sizes, total, _ = _batch_groups(prompt, None)
        rows = json.loads(batch_reply(prompt, reply))
    except (IndexError, KeyError, ValueError, TypeError):
        return 0
    accepted = sum(sizes[row["id"]] for row in rows if row["output"] is not None)
    return round((source_tokens or total) * accepted / total) if total else 0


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
            requests_per_minute=optional_limit("ZHIYI_API_RPM"),
            tokens_per_minute=optional_limit("ZHIYI_API_TPM"),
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
        self.batch_sizing = BatchSizing()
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
        quota_token = _quota_tokens.set(_request_tokens(messages, output_tokens))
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
            self._record_usage(response)
            choice = response.choices[0]
            message = self._remove_cot_content((choice.message.content or "").strip())
            truncated = getattr(choice, "finish_reason", None) == "length"
            if truncated:
                self.admission.count_truncation(batch=batch)
            if batch:
                _batch_truncated.set(truncated)
            tokens, estimated = _completion_tokens(
                getattr(response, "usage", None), message
            )
            if standalone:
                accepted = float(bool(message) and not truncated)
                useful = round(source_tokens * accepted)
                if batch:
                    useful = _accepted_batch_source_tokens(
                        messages[-1]["content"], message, batch_tokens
                    )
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
        finally:
            _batch_input_tokens.reset(batch_token)
            _quota_tokens.reset(quota_token)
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
        deadline_token = _retry_deadline.set(None)
        try:
            for attempt in range(1, attempts + 1):
                self.admission.raise_if_stopped()
                try:
                    return call()
                except Exception as error:
                    self.admission.raise_if_stopped()
                    remaining = network_budget - _network_seconds.get()
                    deadline = _retry_deadline.get()
                    wall_clock = perf_counter()
                    if deadline is not None:
                        remaining = min(remaining, deadline - wall_clock)
                    if (
                        attempt >= attempts
                        or not _is_retryable(error)
                        or remaining <= 0
                    ):
                        raise
                    delay = _retry_delay(error, attempt)
                    if delay >= remaining:
                        raise
                    if deadline is None:
                        _retry_deadline.set(wall_clock + remaining)
                    self.admission.count_retry()
                    if isinstance(error, openai.RateLimitError) or (
                        isinstance(error, openai.APIStatusError)
                        and error.status_code in (408, 500, 502, 503, 504)
                        and _retry_after(error.response.headers) is not None
                    ):
                        continue
                    logger.warning(
                        "Translation attempt %d/%d: %s",
                        attempt,
                        attempts,
                        type(error).__name__,
                    )
                    self.admission.wait_for_retry(delay)
        finally:
            _retry_deadline.reset(deadline_token)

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

        if self.checkpoint is None:
            return self._call_with_retry(send)
        if batch:
            if rate_limit_params.get("adaptive_batch"):
                return self._translate_batch(
                    text, options, budgets, rate_limit_params["paragraph_token_count"]
                )
            # Retry a quick transient failure once. If a whole batch has already
            # taken a long time, let BabelDOC retry its individual paragraphs.
            return self._call_with_retry(send, attempts=2, network_budget=20)
        self.admission.count_fallback()
        started = perf_counter()
        try:
            if (
                self.model_budget is not None
                and rate_limit_params.get("paragraph_token_count") is not None
            ):
                delivery = _delivery.set(False)
                try:
                    return self._translate_single(text, send)
                finally:
                    _delivery.reset(delivery)
            return self._call_with_retry(send, attempts=3)
        finally:
            self.admission.record_fallback_time(perf_counter() - started)

    def _translate_batch(self, prompt, options, budgets, planned_input):
        prefix, items, sizes, total, groups = _batch_groups(
            prompt, self.batch_sizing.target
        )
        self.batch_sizing.record_split("adaptive_size", max(0, len(groups) - 1))
        outputs = {}

        def translate(group, recover):
            weight = sum(sizes[item["id"]] for item in group)
            text, quota = _batch_request(
                prompt, prefix, group, len(items), weight, total, budgets
            )
            _delivery.set(None)
            _token_feedback.set((0, False))
            _batch_truncated.set(False)
            try:
                response = self._call_with_retry(
                    lambda: self._request(
                        [{"role": "user", "content": text}],
                        options,
                        batch=True,
                        output_tokens=quota,
                        batch_tokens=round(planned_input * weight / total),
                    ),
                    attempts=2,
                    network_budget=20,
                )
            except openai.APITimeoutError:
                response = "[]"
            except openai.BadRequestError as error:
                if str(error.code or "").lower() not in {
                    "context_length_exceeded",
                    "context_window_exceeded",
                }:
                    raise
                response = "[]"
            rows = json.loads(batch_reply(text, response))
            accepted_weight = 0
            for row in rows:
                if row["output"] is not None:
                    outputs[row["id"]] = row["output"]
                    accepted_weight += sizes[row["id"]]
            fraction = accepted_weight / weight
            tokens, estimated = _token_feedback.get()
            self.admission.record_result(
                _delivery.get(),
                tokens,
                estimated=estimated,
                accepted=fraction,
                source_tokens=round(planned_input * accepted_weight / total),
            )
            if len(group) > 1:
                self.batch_sizing.observe(
                    weight,
                    tokens * fraction,
                    _network_seconds.get(),
                    fraction,
                    truncated=_batch_truncated.get(),
                )
            if recover:
                missing = [item for item in group if item["id"] not in outputs]
                if len(missing) > 1:
                    self.batch_sizing.record_split("missing_items_retry")
                    # Retry only missing IDs. Reduce a completely failed request
                    # before sending it back to the same model.
                    if len(missing) == len(group):
                        half = len(missing) // 2
                        translate(missing[:half], False)
                        translate(missing[half:], False)
                    else:
                        translate(missing, False)

        try:
            for group in groups:
                translate(group, True)
        except openai.APIError as error:
            if not outputs or not _is_retryable(error):
                raise
        finally:
            # The outer checkpoint stores the canonical reply. Each actual HTTP
            # request above has already contributed its useful-token feedback.
            _delivery.set(None)
            _token_feedback.set((0, False))
        return json.dumps(
            [{"id": item["id"], "output": outputs.get(item["id"])} for item in items],
            ensure_ascii=False,
        )

    def dispatch_tokens(self, method, args, kwargs):
        if method != "llm_translate" or not args or args[0] is None:
            return None
        prompt = args[0]
        limit = (kwargs or {}).get("rate_limit_params") or {}
        budgets = limit.get("output_token_budget")
        if self.checkpoint is not None and self.checkpoint.has_reply(prompt):
            return None
        output = self.admission.batch_output_limit(*budgets) if budgets else None
        if limit.get("adaptive_batch"):
            prefix, items, sizes, total, groups = _batch_groups(
                prompt, self.batch_sizing.target
            )
            group = groups[0]
            weight = sum(sizes[item["id"]] for item in group)
            prompt, output = _batch_request(
                prompt, prefix, group, len(items), weight, total, budgets
            )
        elif self.model_budget is not None and SINGLE_INPUT in prompt:
            prompt = split_single_prompt(prompt, self.model_budget)[0]
            output = self._single_output_cap(prompt)
            if output < 1:
                return None
        return _request_tokens([{"content": prompt}], output)

    def _single_output_cap(self, prompt):
        return min(
            self.model_budget.output_tokens,
            self.model_budget.context_tokens - estimate_tokens(prompt) - 96,
        )

    def _translate_single(self, prompt, send):
        budget = self.model_budget
        framing, delimiter, _ = prompt.partition(SINGLE_INPUT)
        if not delimiter:
            return self._call_with_retry(send, attempts=3)
        prefix_size = len(framing + delimiter)
        started = perf_counter()

        def translate_part(part, split_on_truncation):
            source = part[prefix_size:]
            body = source.strip()
            if not body:
                return source
            cap = self._single_output_cap(part)
            if cap < 1:
                raise ValueError("单段翻译超出模型上下文预算")
            remaining = _RETRY_BUDGET_SECONDS - (perf_counter() - started)
            if remaining <= 0:
                raise TimeoutError("长段落已用完翻译时间预算")
            try:
                translation = self._call_with_retry(
                    lambda: send(part, cap), attempts=3, network_budget=remaining
                )
            except TruncatedTranslationError:
                smaller = split_single_prompt(
                    part, budget, max_input=estimate_tokens(source) // 2
                )
                if not split_on_truncation or len(smaller) == 1:
                    raise
                return "".join(translate_part(piece, False) for piece in smaller)
            if not translation.strip():
                raise ValueError("翻译服务返回了空片段")
            return (
                source[: len(source) - len(source.lstrip())]
                + translation
                + source[len(source.rstrip()) :]
            )

        return "".join(
            translate_part(part, True) for part in split_single_prompt(prompt, budget)
        )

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
