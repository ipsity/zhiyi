"""Adaptive admission for all HTTP attempts made by one translator."""

import logging
import time
from collections import Counter
from collections import deque
from math import ceil
from statistics import median
from threading import Condition
from threading import Event
from typing import NamedTuple

logger = logging.getLogger(__name__)
MAX_ADAPTIVE_REQUESTS = 32
_INITIAL_CONCURRENCY = 4


class Admission(NamedTuple):
    generation: int
    started: float


class AdaptiveLimiter:
    def __init__(
        self,
        maximum: int = MAX_ADAPTIVE_REQUESTS,
        *,
        fixed: bool = False,
    ) -> None:
        self._condition = Condition()
        self._maximum = maximum
        self.limit = maximum if fixed else min(_INITIAL_CONCURRENCY, maximum)
        self._fixed = fixed
        self._stopped = Event()
        self._stop_reason = ""
        self._active = 0
        self._dispatch_admissions = 0
        self._waiting = 0
        self._dispatch_waiting = self._peak_dispatch_waiting = 0
        self._workers = self._peak_workers = 0
        self._retry_wait = 0.0
        self._fallback_time = 0.0
        self._dispatch_wait = self._admission_wait = self._network_time = 0.0
        self._batch_requests = self._batch_input_tokens = 0
        self._stable_limit = None
        self._paused_until = 0.0
        self._probe_required = False
        self._requests_per_minute = None
        self._request_starts = deque()
        self._generation = 0
        self._busy_since = None
        self._last_response = None
        self._successes = 0
        self._consecutive_429 = 0
        self._first_request = None
        self._last_completion = None
        self._latencies = deque(maxlen=128)
        self._first_stream_frame = deque(maxlen=128)
        self._stream_recoveries = 0
        self._limit_changes = deque(maxlen=128)
        self._attempts = self._failures_total = self._peak = self._peak_waiting = 0
        self._rate_limits = self._retries = self._fallbacks = 0
        self._truncated = 0
        self._batch_truncated = 0
        self._batch_json_parse_errors = 0
        self._batch_partial_json_recoveries = 0
        self._batch_missing_items = 0
        self._batch_duplicate_items = 0
        self._batch_empty_outputs = 0
        self._batch_unexpected_items = 0
        self._server_errors = self._transport_errors = 0
        self._request_errors: Counter[str] = Counter()
        self._http_error_statuses: Counter[int] = Counter()
        self._last_request_error = None
        self._tokens = self._estimated_tokens = 0
        self._api_prompt_tokens = self._api_reasoning_tokens = 0
        self._prompt_usage_responses = self._reasoning_usage_responses = 0
        self._accepted_tokens = 0
        self._source_tokens = 0
        self._effective_requests = 0

    @property
    def maximum(self) -> int:
        return self._maximum

    def stop(self, reason: str) -> None:
        with self._condition:
            if not self._stopped.is_set():
                self._stop_reason = reason
                self._stopped.set()
                self._condition.notify_all()

    def raise_if_stopped(self) -> None:
        if self._stopped.is_set():
            raise RuntimeError(self._stop_reason)

    def wait_for_retry(self, delay: float) -> None:
        started = time.monotonic()
        self._stopped.wait(delay)
        with self._condition:
            self._retry_wait += time.monotonic() - started
        self.raise_if_stopped()

    def count_retry(self, delay: float = 0.0) -> None:
        with self._condition:
            self._retries += 1
            self._retry_wait += delay

    def count_fallback(self) -> None:
        with self._condition:
            self._fallbacks += 1

    def record_fallback_time(self, seconds: float) -> None:
        with self._condition:
            self._fallback_time += seconds

    def count_truncation(self, *, batch: bool = False) -> None:
        with self._condition:
            self._truncated += 1
            self._batch_truncated += int(batch)

    def record_request_error(
        self, kind: str, *, status: int | None = None, retry_after: float | None = None
    ) -> None:
        with self._condition:
            self._request_errors[kind] += 1
            if status is not None:
                self._http_error_statuses[status] += 1
            self._last_request_error = {
                "type": kind,
                "http_status": status,
                "retry_after_seconds": retry_after,
                "unix_time": round(time.time(), 3),
            }

    def record_batch_reply_diagnostics(self, diagnostics: dict) -> None:
        """Accumulate structural problems found while normalizing a batch reply."""
        with self._condition:
            self._batch_json_parse_errors += int(
                diagnostics.get("batch_json_parse_errors", 0)
            )
            self._batch_partial_json_recoveries += int(
                diagnostics.get("batch_partial_json_recoveries", 0)
            )
            self._batch_missing_items += int(diagnostics.get("batch_missing_items", 0))
            self._batch_duplicate_items += int(
                diagnostics.get("batch_duplicate_items", 0)
            )
            self._batch_empty_outputs += int(diagnostics.get("batch_empty_outputs", 0))
            self._batch_unexpected_items += int(
                diagnostics.get("batch_unexpected_items", 0)
            )

    def batch_output_limit(self, initial: int, ceiling: int) -> int:
        """Widen output after truncation within the planner's context ceiling."""
        with self._condition:
            if (
                self._batch_truncated
                and self._batch_truncated * 20 >= self._batch_requests
            ):
                return ceiling
            return initial

    def dispatch_state(self, waiting: int, running: int) -> None:
        with self._condition:
            self._workers = running
            self._peak_workers = max(self._peak_workers, running)
            if self._stopped.is_set():
                self._dispatch_waiting = 0
                self.raise_if_stopped()
            self._dispatch_waiting = waiting
            self._peak_dispatch_waiting = max(self._peak_dispatch_waiting, waiting)

    def try_start(self, wait: float = 0.0) -> tuple[Admission | None, float]:
        """Nonblocking admission for the document scheduler."""
        with self._condition:
            self.raise_if_stopped()
            now = time.monotonic()
            delay = self._ready_at(now) - now
            if delay > 0:
                return None, delay
            self._dispatch_admissions += 1
            self._dispatch_wait += wait
            return self._begin(now, now), 0.0

    def _ready_at(self, now: float):
        if self._active >= self.limit or (self._probe_required and self._active):
            return float("inf")
        while self._request_starts and self._request_starts[0] <= now - 60:
            self._request_starts.popleft()
        ready = max(now, self._paused_until)
        if (
            self._requests_per_minute
            and len(self._request_starts) >= self._requests_per_minute
        ):
            ready = max(ready, self._request_starts[-self._requests_per_minute] + 60)
        return ready

    def observe_request_limit(self, limit: int) -> None:
        with self._condition:
            self._requests_per_minute = limit
            self._condition.notify_all()

    def record_batch_request(self, tokens: int) -> None:
        with self._condition:
            self._batch_requests += 1
            self._batch_input_tokens += tokens

    def record_api_usage(self, prompt_tokens, reasoning_tokens) -> None:
        with self._condition:
            if type(prompt_tokens) is int and prompt_tokens >= 0:
                self._api_prompt_tokens += prompt_tokens
                self._prompt_usage_responses += 1
            if type(reasoning_tokens) is int and reasoning_tokens >= 0:
                self._api_reasoning_tokens += reasoning_tokens
                self._reasoning_usage_responses += 1

    def note_stream_frame(self, first_frame_seconds: float | None) -> None:
        with self._condition:
            self._last_response = time.monotonic()
            if first_frame_seconds is not None:
                self._first_stream_frame.append(first_frame_seconds)

    def count_stream_recovery(self) -> None:
        with self._condition:
            self._stream_recoveries += 1

    def snapshot(self):
        with self._condition:
            now = time.monotonic()
            elapsed = (
                (self._last_completion - self._first_request)
                if self._last_completion is not None
                else 0
            )
            latencies = sorted(self._latencies)
            idle = None
            if self._busy_since is not None:
                last_activity = max(
                    self._busy_since, self._last_response or self._busy_since
                )
                idle = int(now - last_activity)
            return {
                "in_flight": self._active,
                "waiting": self._waiting + self._dispatch_waiting,
                "http_waiting": self._waiting,
                "dispatch_waiting": self._dispatch_waiting,
                "peak_dispatch_waiting": self._peak_dispatch_waiting,
                "workers_running": self._workers,
                "peak_workers_running": self._peak_workers,
                "limit": self.limit,
                "capacity": self.maximum,
                "peak_in_flight": self._peak,
                "peak_waiting": self._peak_waiting,
                "attempts": self._attempts,
                "dispatch_wait_seconds": round(self._dispatch_wait, 3),
                "http_admission_wait_seconds": round(self._admission_wait, 3),
                "http_network_seconds": round(self._network_time, 3),
                "retry_wait_seconds": round(self._retry_wait, 3),
                "fallback_seconds": round(self._fallback_time, 3),
                "dispatch_admissions": self._dispatch_admissions,
                "batch_requests": self._batch_requests,
                "batch_input_tokens": self._batch_input_tokens,
                "average_batch_input_tokens": round(
                    self._batch_input_tokens / self._batch_requests, 2
                )
                if self._batch_requests
                else None,
                "failed_attempts": self._failures_total,
                "http_429": self._rate_limits,
                "requests_per_minute": self._requests_per_minute,
                "cooldown_remaining_seconds": round(
                    max(0.0, self._paused_until - now), 3
                ),
                "request_errors": dict(self._request_errors),
                "http_error_statuses": dict(self._http_error_statuses),
                "last_request_error": self._last_request_error,
                "response_errors": {
                    kind: total
                    for kind, total in {
                        "truncated_response": self._truncated,
                        "invalid_batch_json": self._batch_json_parse_errors,
                        "missing_batch_item": self._batch_missing_items,
                        "duplicate_batch_item": self._batch_duplicate_items,
                        "empty_batch_item": self._batch_empty_outputs,
                        "unexpected_batch_item": self._batch_unexpected_items,
                    }.items()
                    if total
                },
                "consecutive_429": self._consecutive_429,
                "batch_json_parse_errors": self._batch_json_parse_errors,
                "batch_partial_json_recoveries": self._batch_partial_json_recoveries,
                "batch_missing_items": self._batch_missing_items,
                "batch_duplicate_items": self._batch_duplicate_items,
                "batch_empty_outputs": self._batch_empty_outputs,
                "batch_unexpected_items": self._batch_unexpected_items,
                "http_5xx": self._server_errors,
                "transport_errors": self._transport_errors,
                "retries": self._retries,
                "fallback_requests": self._fallbacks,
                "truncated_responses": self._truncated,
                "truncated_batches": self._batch_truncated,
                "completion_tokens": self._tokens,
                "api_usage": {
                    "prompt_tokens": self._api_prompt_tokens
                    if self._prompt_usage_responses
                    else None,
                    "reasoning_tokens": self._api_reasoning_tokens
                    if self._reasoning_usage_responses
                    else None,
                    "responses_with_prompt_usage": self._prompt_usage_responses,
                    "responses_with_reasoning_usage": self._reasoning_usage_responses,
                },
                "stream_first_frame_p50_ms": round(
                    1000 * median(self._first_stream_frame)
                )
                if self._first_stream_frame
                else None,
                "stream_partial_recoveries": self._stream_recoveries,
                "accepted_completion_tokens": self._accepted_tokens,
                "accepted_source_tokens": self._source_tokens,
                "effective_requests": self._effective_requests,
                "effective_source_tokens_per_second": round(
                    self._source_tokens / elapsed, 2
                )
                if elapsed > 0
                else 0,
                "estimated_completion_tokens": self._estimated_tokens,
                "tokens_per_second": round(self._tokens / elapsed, 2)
                if elapsed > 0
                else 0,
                "latency_p50_ms": round(1000 * median(latencies))
                if latencies
                else None,
                "latency_p95_ms": round(
                    1000 * latencies[ceil(len(latencies) * 0.95) - 1]
                )
                if latencies
                else None,
                "limit_changes": list(self._limit_changes),
                "seconds_since_response": idle,
            }

    def acquire(self) -> Admission:
        """Block until an in-flight slot is available."""
        queued_at = time.monotonic()
        with self._condition:
            self._waiting += 1
            try:
                while True:
                    self.raise_if_stopped()
                    now = time.monotonic()
                    delay = self._ready_at(now) - now
                    if delay <= 0:
                        return self._begin(now, queued_at)
                    self._peak_waiting = max(self._peak_waiting, self._waiting)
                    self._condition.wait(min(delay, 60))
            finally:
                self._waiting -= 1

    def _begin(self, now, queued_at):
        if not self._active:
            self._busy_since = now
        self._active += 1
        self._attempts += 1
        self._request_starts.append(now)
        if self._first_request is None:
            self._first_request = now
        self._peak = max(self._peak, self._active)
        self._admission_wait += now - queued_at
        return Admission(self._generation, now)

    def release(
        self,
        admission: Admission,
        *,
        status: int | None,
        track_result: bool = False,
        rate_limit_kind: str | None = None,
        retry_after: float | None = None,
    ):
        with self._condition:
            self._active -= 1
            if not self._active:
                self._busy_since = None
            now = time.monotonic()
            self._last_completion = now
            self._peak_waiting = max(self._peak_waiting, self._waiting)
            latency = max(0.0, now - admission.started)
            self._latencies.append(latency)
            self._network_time += latency
            if status is None or not 200 <= status < 300:
                self._failures_total += 1
            if status is None:
                self._transport_errors += 1
            elif status >= 500:
                self._server_errors += 1
            if status is not None:
                self._last_response = now
            successful = status is not None and 200 <= status < 300
            if status == 429:
                self._rate_limits += 1
                if not self._stopped.is_set():
                    self._on_rate_limit(admission, now, rate_limit_kind, retry_after)
            elif successful:
                if admission.generation == self._generation:
                    self._probe_required = False
                    self._consecutive_429 = 0
                if not track_result:
                    self._on_success(admission)
            self._condition.notify_all()
            return admission if successful and track_result else None

    def _on_success(self, admission: Admission) -> None:
        if admission.generation != self._generation or self._stopped.is_set():
            return
        if self._fixed or self.limit >= self._maximum:
            return
        self._successes = min(self.limit, self._successes + 1)
        if (self._waiting or self._dispatch_waiting) and self._successes >= self.limit:
            self._stable_limit = self.limit
            self._successes = 0
            self._set_limit(self.limit + 1, "successful concurrency probe")

    def _on_rate_limit(
        self,
        admission: Admission,
        now: float,
        kind: str | None,
        retry_after: float | None,
    ) -> None:
        if retry_after is not None:
            self._paused_until = max(self._paused_until, now + retry_after)
            self._probe_required = True
        if admission.generation != self._generation:
            return
        self._generation += 1
        self._successes = 0
        self._consecutive_429 += 1
        self._probe_required = True
        if not retry_after and kind != "concurrency_limit":
            cooldown = min(60, 1 << min(self._consecutive_429 - 1, 6))
            self._paused_until = max(self._paused_until, now + cooldown)
        if self._fixed or kind in {"request_rate_limit", "token_rate_limit"}:
            return
        target = (
            self._stable_limit
            if self._stable_limit is not None
            else max(1, min(self.limit - 1, ceil(self.limit * 0.7)))
        )
        self._stable_limit = None
        self._set_limit(target, "API throttled (HTTP 429)")

    def record_result(
        self,
        feedback: Admission | None,
        tokens: int,
        *,
        estimated: bool = False,
        accepted: float = 1.0,
        source_tokens: int = 0,
    ):
        if feedback is None:
            return
        with self._condition:
            self._tokens += tokens
            self._accepted_tokens += round(tokens * accepted)
            self._source_tokens += source_tokens
            self._effective_requests += int(source_tokens > 0)
            if estimated:
                self._estimated_tokens += tokens
            if accepted > 0 or source_tokens > 0:
                self._on_success(feedback)
                self._condition.notify_all()

    def _set_limit(self, limit: int, reason: str) -> None:
        previous = self.limit
        self.limit = limit
        if previous != limit:
            self._limit_changes.append(
                {"from": previous, "to": limit, "reason": reason}
            )
            logger.info("API concurrency %d -> %d (%s)", previous, limit, reason)
