"""Adaptive admission for all HTTP attempts made by one translator."""

import logging
import re
import time
from collections import deque
from contextvars import ContextVar
from dataclasses import dataclass
from math import ceil
from statistics import median
from threading import Condition
from threading import Event
from typing import NamedTuple

logger = logging.getLogger(__name__)
MAX_ADAPTIVE_REQUESTS = 32
_INITIAL_CONCURRENCY = 4
dispatch_reservation = ContextVar("translation_dispatch_reservation", default=None)


class Admission(NamedTuple):
    generation: int
    started: float


@dataclass
class DispatchReservation:
    limiter: "AdaptiveLimiter"
    tokens: int
    pending: bool = True


@dataclass
class _QuotaWindow:
    remaining: int
    resets_at: float
    capacity: int
    interval: float


class AdaptiveLimiter:
    def __init__(
        self,
        maximum: int = MAX_ADAPTIVE_REQUESTS,
        *,
        fixed: bool = False,
        requests_per_minute: int | None = None,
        tokens_per_minute: int | None = None,
    ) -> None:
        self._condition = Condition()
        self._maximum = maximum
        self.limit = maximum if fixed else min(_INITIAL_CONCURRENCY, maximum)
        self._fixed = fixed
        self._stopped = Event()
        self._stop_reason = ""
        self._active = 0
        self._active_tokens = 0
        self._reserved = 0
        self._reserved_tokens = 0
        self._dispatch_admissions = 0
        self._quota_windows = {}
        self._minute_limits = (requests_per_minute, tokens_per_minute)
        self._minute_starts = deque()
        self._minute_tokens = 0
        self._waiting = 0
        self._dispatch_waiting = self._peak_dispatch_waiting = 0
        self._workers = self._peak_workers = 0
        self._retry_wait = 0.0
        self._fallback_time = 0.0
        self._dispatch_wait = self._admission_wait = self._network_time = 0.0
        self._batch_requests = self._batch_input_tokens = 0
        self._generation = 0
        self._cooldown_until = 0.0
        self._busy_since = None
        self._last_response = None
        self._successes = 0
        self._consecutive_429 = 0
        self._queue = deque()
        self._first_request = None
        self._last_completion = None
        self._latencies = deque(maxlen=128)
        self._limit_changes = deque(maxlen=128)
        self._attempts = self._failures_total = self._peak = self._peak_waiting = 0
        self._rate_limits = self._retries = self._fallbacks = 0
        self._truncated = 0
        self._batch_truncated = 0
        self._server_errors = self._transport_errors = 0
        self._tokens = self._estimated_tokens = 0
        self._accepted_tokens = 0
        self._source_tokens = 0
        self._effective_requests = 0

    @property
    def maximum(self) -> int:
        return self._maximum

    @property
    def condition(self):
        return self._condition

    def reservation_delay(self, tokens):
        now = time.monotonic()
        if self._next_waiter(now) is not None:
            return None
        ready = self._ready_at(now, tokens)
        return max(0.001, ready - now) if ready != float("inf") else None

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

    def count_retry(self) -> None:
        with self._condition:
            self._retries += 1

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

    def batch_output_limit(self, initial: int, ceiling: int) -> int:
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

    def try_reserve(self, tokens: int):
        with self._condition:
            self.raise_if_stopped()
            now = time.monotonic()
            self._check_token_limit(tokens)
            if self._ready_at(now, tokens) > now or self._next_waiter(now) is not None:
                return None
            reservation = DispatchReservation(self, tokens)
            self._reserved += 1
            self._reserved_tokens += tokens
            return reservation

    def _drop_reservation(self, reservation) -> None:
        if reservation.pending:
            reservation.pending = False
            self._reserved -= 1
            self._reserved_tokens -= reservation.tokens
            self._condition.notify_all()

    def discard_reservation(self, reservation) -> None:
        if reservation is not None:
            with self._condition:
                self._drop_reservation(reservation)

    def _check_token_limit(self, tokens):
        if self._minute_limits[1] and tokens > self._minute_limits[1]:
            raise ValueError("翻译请求预估 Token 超过配置的每分钟额度")
        if any(
            tokens > window.capacity
            for resource, window in self._quota_windows.items()
            if resource != "requests"
        ):
            raise ValueError("翻译请求预估 Token 超过服务商配额")

    def _ready_at(self, now: float, tokens: int):
        if self._active + self._reserved >= self.limit:
            return float("inf")
        return max(self._cooldown_until, self._quota_ready_at(now, tokens))

    def _next_waiter(self, now):
        return next(
            (ticket for ticket in self._queue if self._ready_at(now, ticket[1]) <= now),
            None,
        )

    def _quota_ready_at(self, now: float, tokens: int) -> float:
        ready_at = now
        for resource, window in self._quota_windows.items():
            if now >= window.resets_at:
                # Keep the known cap while the next response refreshes the window.
                window.remaining = window.capacity
                window.resets_at = now + window.interval
            cost = 1 if resource == "requests" else tokens
            reserved = (
                self._reserved if resource == "requests" else self._reserved_tokens
            )
            if window.remaining - reserved < cost:
                ready_at = max(ready_at, window.resets_at)
        while self._minute_starts and self._minute_starts[0][0] <= now - 60:
            self._minute_tokens -= self._minute_starts.popleft()[1]
        rpm, tpm = self._minute_limits
        if (rpm and len(self._minute_starts) + self._reserved >= rpm) or (
            tpm and self._minute_tokens + self._reserved_tokens + tokens > tpm
        ):
            ready_at = (
                max(ready_at, self._minute_starts[0][0] + 60)
                if self._minute_starts
                else float("inf")
            )
        return ready_at

    def _observe_quota(self, headers, now: float) -> None:
        for resource in ("requests", "tokens", "project-tokens"):
            try:
                remaining = int(headers[f"x-ratelimit-remaining-{resource}"])
                capacity = int(headers[f"x-ratelimit-limit-{resource}"])
                reset = headers[f"x-ratelimit-reset-{resource}"].strip().lower()
                parts = re.findall(r"(\d+(?:\.\d+)?)(ms|s|m|h)", reset)
                if reset.isdecimal():
                    delay = int(reset)
                elif "".join(value + unit for value, unit in parts) == reset:
                    delay = sum(
                        float(value) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[unit]
                        for value, unit in parts
                    )
                else:
                    continue
                if capacity < 1 or remaining < 0 or not 0 < delay <= 3600:
                    continue
            except (KeyError, ValueError):
                continue
            previous = self._quota_windows.get(resource)
            outstanding = (
                self._active if resource == "requests" else self._active_tokens
            )
            balance = min(capacity, remaining) - outstanding
            interval = delay
            if previous and now < previous.resets_at:
                balance = min(previous.remaining, balance)
                delay = min(delay, previous.resets_at - now)
                interval = max(interval, previous.interval)
            self._quota_windows[resource] = _QuotaWindow(
                balance, now + delay, capacity, interval
            )

    def record_dispatch(self, batch_wait: float) -> None:
        with self._condition:
            self._dispatch_wait += batch_wait

    def record_batch_request(self, tokens: int) -> None:
        with self._condition:
            self._batch_requests += 1
            self._batch_input_tokens += tokens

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
                "quota_wait_seconds": round(
                    min(60, self._quota_ready_at(now, 1) - now), 3
                ),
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
                "consecutive_429": self._consecutive_429,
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
                    1000 * latencies[ceil(len(latencies) * 0.95) - 1]
                )
                if latencies
                else None,
                "limit_changes": list(self._limit_changes),
                "seconds_since_response": idle,
                "cooldown_seconds": ceil(max(0, self._cooldown_until - now)),
            }

    def acquire(self, tokens: int = 1) -> Admission:
        queued_at = time.monotonic()
        with self._condition:
            self.raise_if_stopped()
            self._check_token_limit(tokens)
            reservation = dispatch_reservation.get()
            if reservation and reservation.limiter is self and reservation.pending:
                self._drop_reservation(reservation)
                if (
                    tokens <= reservation.tokens
                    and self._ready_at(queued_at, tokens) <= queued_at
                ):
                    self._dispatch_admissions += 1
                    return self._begin(queued_at, queued_at, tokens)
            self._waiting += 1
            ticket = (object(), tokens)
            self._queue.append(ticket)
            try:
                while True:
                    self.raise_if_stopped()
                    self._check_token_limit(tokens)
                    self._peak_waiting = max(
                        self._peak_waiting,
                        self._waiting - int(self._active < self.limit),
                    )
                    now = time.monotonic()
                    delay = self._ready_at(now, tokens) - now
                    if delay > 0:
                        self._condition.wait(min(delay, 60.0))
                        continue
                    if self._next_waiter(now) is not ticket:
                        self._condition.wait()
                        continue
                    return self._begin(now, queued_at, tokens)
            finally:
                self._waiting -= 1
                self._queue.remove(ticket)
                self._condition.notify_all()

    def _begin(self, now, queued_at, tokens):
        if not self._active:
            self._busy_since = now
        self._active += 1
        self._active_tokens += tokens
        if any(self._minute_limits):
            self._minute_starts.append((now, tokens))
            self._minute_tokens += tokens
        for resource, window in self._quota_windows.items():
            cost = 1 if resource == "requests" else tokens
            window.remaining -= cost
        self._attempts += 1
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
        retry_after: float | None = None,
        track_result: bool = False,
        quota_headers=None,
        reserved_tokens: int = 1,
    ):
        with self._condition:
            self._active -= 1
            self._active_tokens -= reserved_tokens
            if not self._active:
                self._busy_since = None
            now = time.monotonic()
            if quota_headers:
                self._observe_quota(quota_headers, now)
            self._last_completion = now
            self._peak_waiting = max(self._peak_waiting, self._waiting)
            self._latencies.append(now - admission.started)
            self._network_time += now - admission.started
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
                    self._on_rate_limit(now, retry_after)
            elif successful and not track_result:
                self._on_success(admission)
            self._condition.notify_all()
            return admission if successful and track_result else None

    def _on_success(self, admission: Admission) -> None:
        if admission.generation != self._generation or self._stopped.is_set():
            return
        self._consecutive_429 = 0
        if not self._fixed and self.limit < self._maximum:
            self._successes = min(self.limit, self._successes + 1)
            if (
                self._waiting or self._dispatch_waiting
            ) and self._successes == self.limit:
                self._successes = 0
                self._set_limit(
                    min(self._maximum, (3 * self.limit + 1) // 2),
                    "completed concurrency-sized success count",
                )

    def _on_rate_limit(self, now: float, retry_after: float | None) -> None:
        # Requests already in flight can finish, but their results must not
        # erase the 429 streak or refill the success count for a new wave.
        self._generation += 1
        self._successes = 0
        self._consecutive_429 += 1
        delay = (
            retry_after
            if retry_after is not None
            else 2 ** min(self._consecutive_429 - 1, 3)
        )
        self._cooldown_until = max(self._cooldown_until, now + delay)
        if not self._fixed:
            self._set_limit(max(1, (7 * self.limit + 9) // 10), "HTTP 429")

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
