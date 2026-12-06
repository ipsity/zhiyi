"""Bounded concurrency gate and diagnostics; no provider-side throttling."""

import time
from collections import deque
from statistics import median
from threading import Condition
from threading import Event
from typing import NamedTuple

MAX_ADAPTIVE_REQUESTS = 32


class Admission(NamedTuple):
    generation: int
    started: float


class AdaptiveLimiter:
    """Enforce only a local in-flight safety ceiling.

    Provider RPM/TPM headers, Retry-After, 429s and 5xx responses never pause
    unrelated work or alter concurrency. Retries are scheduled per request.
    """

    def __init__(self, maximum: int = MAX_ADAPTIVE_REQUESTS) -> None:
        if not 1 <= maximum <= MAX_ADAPTIVE_REQUESTS:
            raise ValueError(
                f"Concurrency must be between 1 and {MAX_ADAPTIVE_REQUESTS}"
            )
        self._condition = Condition()
        self._maximum = maximum
        self.limit = maximum
        self._stopped = Event()
        self._stop_reason = ""
        self._active = 0
        self._active_tokens = 0
        self._dispatch_admissions = 0
        self._waiting = 0
        self._dispatch_waiting = self._peak_dispatch_waiting = 0
        self._workers = self._peak_workers = 0
        self._retry_wait = 0.0
        self._fallback_time = 0.0
        self._dispatch_wait = self._admission_wait = self._network_time = 0.0
        self._batch_requests = self._batch_input_tokens = 0
        self._busy_since = None
        self._last_response = None
        self._first_request = None
        self._last_completion = None
        self._latencies = deque(maxlen=128)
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
        self._tokens = self._estimated_tokens = 0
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
        self._stopped.wait(max(0.0, delay))
        with self._condition:
            self._retry_wait += time.monotonic() - started
        self.raise_if_stopped()

    def count_retry(self, delay: float = 0.0) -> None:
        with self._condition:
            self._retries += 1
            self._retry_wait += max(0.0, delay)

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
            self.raise_if_stopped()
            self._dispatch_waiting = waiting
            self._peak_dispatch_waiting = max(self._peak_dispatch_waiting, waiting)

    def try_start(
        self, tokens: int, wait: float = 0.0
    ) -> tuple[Admission | None, float]:
        """Admit immediately unless the local in-flight safety ceiling is full."""
        with self._condition:
            self.raise_if_stopped()
            now = time.monotonic()
            if self._active >= self.limit:
                return None, float("inf")
            self._dispatch_admissions += 1
            self._dispatch_wait += wait
            return self._begin(now, now, tokens), 0.0

    def snapshot(self):
        with self._condition:
            now = time.monotonic()
            elapsed = (
                self._last_completion - self._first_request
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
                "in_flight_tokens": self._active_tokens,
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
                    1000 * latencies[(len(latencies) * 95 + 99) // 100 - 1]
                )
                if latencies
                else None,
                "limit_changes": [],
                "seconds_since_response": idle,
            }

    def acquire(self, tokens: int = 1) -> Admission:
        """Block only when the local in-flight safety ceiling is full."""
        queued_at = time.monotonic()
        with self._condition:
            self._waiting += 1
            try:
                while True:
                    self.raise_if_stopped()
                    now = time.monotonic()
                    if self._active < self.limit:
                        return self._begin(now, queued_at, tokens)
                    self._peak_waiting = max(self._peak_waiting, self._waiting)
                    self._condition.wait()
            finally:
                self._waiting -= 1

    def _begin(self, now: float, queued_at: float, tokens: int) -> Admission:
        if not self._active:
            self._busy_since = now
        self._active += 1
        self._active_tokens += max(0, tokens)
        self._attempts += 1
        if self._first_request is None:
            self._first_request = now
        self._peak = max(self._peak, self._active)
        self._admission_wait += now - queued_at
        return Admission(0, now)

    def release(
        self,
        admission: Admission,
        *,
        status: int | None,
        track_result: bool = False,
        reserved_tokens: int = 1,
    ):
        with self._condition:
            if self._active <= 0:
                raise RuntimeError("Request admission released more than once")
            self._active -= 1
            self._active_tokens = max(0, self._active_tokens - max(0, reserved_tokens))
            now = time.monotonic()
            if not self._active:
                self._busy_since = None
            self._last_completion = now
            self._peak_waiting = max(self._peak_waiting, self._waiting)
            latency = max(0.0, now - admission.started)
            self._latencies.append(latency)
            self._network_time += latency
            if status is None or not 200 <= status < 300:
                self._failures_total += 1
            if status is None:
                self._transport_errors += 1
            elif status == 429:
                self._rate_limits += 1
            elif status >= 500:
                self._server_errors += 1
            if status is not None:
                self._last_response = now
            self._condition.notify_all()
            successful = status is not None and 200 <= status < 300
            return admission if successful and track_result else None

    def record_batch_request(self, tokens: int) -> None:
        with self._condition:
            self._batch_requests += 1
            self._batch_input_tokens += tokens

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
            self._condition.notify_all()
