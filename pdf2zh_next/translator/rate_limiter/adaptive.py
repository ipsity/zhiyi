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
_STARTUP_PROBE_INTERVAL = 0.75
_STARTUP_PROBE_LIMIT = 8
dispatch_reservation = ContextVar("translation_dispatch_reservation", default=None)
_CONGESTION_ERRORS = frozenset({None, 408, 500, 502, 503, 504})


class Admission(NamedTuple):
    generation: int
    started: float


@dataclass
class DispatchReservation:
    limiter: "AdaptiveLimiter"
    tokens: int
    pending: bool = True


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
        self.limit = maximum if fixed else min(2, maximum)
        self._fixed = fixed
        self._stopped = Event()
        self._stop_reason = ""
        self._active = 0
        self._active_tokens = 0
        self._reserved = 0
        self._reserved_tokens = 0
        self._last_reservation = float("-inf")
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
        self._last_start = float("-inf")
        self._busy_since = None
        self._last_response = None
        self._startup_probing = not fixed
        self._spacing = 0.0
        self._samples: list[float] = []
        self._reference: float | None = None
        self._slow_windows = 0
        self._limited_waves = 0
        self._recovering = False
        self._failures = 0
        self._recent_health = deque(maxlen=8)
        self._window_started = None
        self._window_ended = 0.0
        self._window_tokens = 0
        self._reference_rate = None
        self._growth_after = 0.0
        self._queue = deque()
        self._first_request = None
        self._last_completion = None
        self._latencies = deque(maxlen=128)
        self._recent_tokens = deque()
        self._limit_changes = deque(maxlen=128)
        self._attempts = self._failures_total = self._peak = self._peak_waiting = 0
        self._rate_limits = self._retries = self._fallbacks = 0
        self._truncated = 0
        self._batch_truncated = 0
        self._server_errors = self._transport_errors = 0
        self._tokens = self._estimated_tokens = 0
        self._accepted_tokens = 0

    @property
    def maximum(self) -> int:
        return self._maximum

    @property
    def condition(self):
        return self._condition

    def reservation_delay(self, tokens):
        now = time.monotonic()
        if self._queue:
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
            if self._queue or self._ready_at(now, tokens) > now:
                return None
            self._probe_if_saturated()
            reservation = DispatchReservation(self, tokens)
            self._reserved += 1
            self._reserved_tokens += tokens
            self._last_reservation = now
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

    def _ready_at(self, now: float, tokens: int):
        last = max(self._last_start, self._last_reservation)
        ready_at = max(
            self._cooldown_until,
            last + self._spacing,
            self._quota_ready_at(now, tokens),
        )
        if self._active + self._reserved >= self.limit:
            if not self._can_probe_startup():
                return float("inf")
            ready_at = max(ready_at, last + _STARTUP_PROBE_INTERVAL)
        return ready_at

    def _probe_if_saturated(self):
        if self._active + self._reserved >= self.limit:
            self._set_limit(self.limit + 1, "startup probe with queued work")

    def _quota_ready_at(self, now: float, tokens: int) -> float:
        ready_at = now
        for resource, (remaining, resets_at, capacity) in self._quota_windows.items():
            cost = 1 if resource == "requests" else tokens
            reserved = (
                self._reserved if resource == "requests" else self._reserved_tokens
            )
            if now < resets_at and remaining - reserved < min(cost, capacity):
                ready_at = max(ready_at, resets_at)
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
            if previous and now < previous[1]:
                balance = min(previous[0], balance)
                delay = min(delay, previous[1] - now)
            self._quota_windows[resource] = (balance, now + delay, capacity)

    def record_dispatch(self, batch_wait: float) -> None:
        with self._condition:
            self._dispatch_wait += batch_wait

    def record_batch_request(self, tokens: int) -> None:
        with self._condition:
            self._batch_requests += 1
            self._batch_input_tokens += tokens

    def _can_probe_startup(self) -> bool:
        return self._startup_probing and self.limit < min(
            _STARTUP_PROBE_LIMIT, self._maximum
        )

    def _expire_tokens(self, now: float) -> None:
        while self._recent_tokens and self._recent_tokens[0][0] < now - 10:
            self._recent_tokens.popleft()

    def snapshot(self):
        with self._condition:
            now = time.monotonic()
            self._expire_tokens(now)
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
                "http_5xx": self._server_errors,
                "transport_errors": self._transport_errors,
                "retries": self._retries,
                "fallback_requests": self._fallbacks,
                "truncated_responses": self._truncated,
                "truncated_batches": self._batch_truncated,
                "completion_tokens": self._tokens,
                "accepted_completion_tokens": self._accepted_tokens,
                "estimated_completion_tokens": self._estimated_tokens,
                "tokens_per_second": round(self._tokens / elapsed, 2)
                if elapsed > 0
                else 0,
                "recent_tokens_per_second": round(
                    sum(n for _, n in self._recent_tokens)
                    / min(10, max(1, now - self._first_request)),
                    2,
                )
                if self._first_request is not None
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

    def acquire(
        self, tokens: int = 1, *, retry_deadline: float | None = None
    ) -> Admission:
        queued_at = time.monotonic()
        with self._condition:
            self.raise_if_stopped()
            self._check_token_limit(tokens)
            reservation = dispatch_reservation.get()
            if reservation and reservation.limiter is self and reservation.pending:
                self._drop_reservation(reservation)
                if (
                    tokens <= reservation.tokens
                    and queued_at
                    >= max(
                        self._cooldown_until, self._quota_ready_at(queued_at, tokens)
                    )
                    and self._active < self.limit
                ):
                    self._dispatch_admissions += 1
                    return self._begin(queued_at, queued_at, tokens)
            self._waiting += 1
            ticket = object()
            self._queue.append(ticket)
            try:
                while True:
                    self.raise_if_stopped()
                    retry_remaining = (
                        retry_deadline - time.perf_counter()
                        if retry_deadline is not None
                        else 60.0
                    )
                    if retry_remaining <= 0:
                        raise TimeoutError("翻译请求已用完重试时间预算")
                    self._peak_waiting = max(
                        self._peak_waiting,
                        self._waiting - int(self._active < self.limit),
                    )
                    if self._queue[0] is not ticket:
                        self._condition.wait(retry_remaining)
                        continue
                    now = time.monotonic()
                    delay = self._ready_at(now, tokens) - now
                    if delay > 0:
                        self._condition.wait(min(delay, retry_remaining, 60.0))
                        continue
                    self._probe_if_saturated()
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
        for resource, (remaining, resets_at, capacity) in self._quota_windows.items():
            cost = 1 if resource == "requests" else tokens
            self._quota_windows[resource] = (remaining - cost, resets_at, capacity)
        self._attempts += 1
        if self._first_request is None:
            self._first_request = now
        self._peak = max(self._peak, self._active)
        self._last_start = now
        self._admission_wait += now - queued_at
        return Admission(self._generation, now)

    def release(
        self,
        admission: Admission,
        *,
        status: int | None,
        retry_after: float | None = None,
        defer_success: bool = False,
        quota_headers=None,
        reserved_tokens: int = 1,
    ):
        with self._condition:
            saturated = (
                self._waiting > 0
                or self._dispatch_waiting > 0
                or self._active >= self.limit
            )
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
            current = admission.generation == self._generation
            feedback = None
            if status == 429 or status in _CONGESTION_ERRORS:
                self._startup_probing = False
            if status == 429:
                self._rate_limits += 1
                if current:
                    self._limited_waves += 1
                    observed_interval = (self._reference or 0.1) / self.limit
                    self._spacing = min(
                        10.0, max(0.02, observed_interval, self._spacing * 2)
                    )
                    self._decrease("HTTP 429")
                if current or retry_after is not None:
                    pause = (
                        max(0.25, retry_after)
                        if retry_after is not None
                        else 0.75 * 2 ** min(self._limited_waves - 1, 4)
                    )
                    self._cooldown_until = max(self._cooldown_until, now + pause)
            elif status in _CONGESTION_ERRORS:
                if retry_after is not None:
                    self._cooldown_until = max(self._cooldown_until, now + retry_after)
            if current and status in _CONGESTION_ERRORS:
                self._failures += 1
                self._recent_health.append(False)
                repeated_errors = (
                    len(self._recent_health) == 8
                    and self._recent_health.count(False) >= 3
                )
                if not self._fixed and (self._failures >= 3 or repeated_errors):
                    self._decrease("elevated transport or server failure rate")
                    self._failures = 0
                    if self.limit == 1:
                        self._cooldown_until = max(self._cooldown_until, now + 2)
            elif status is not None and 200 <= status < 300:
                self._failures = 0
                if current:
                    self._recent_health.append(True)
                if defer_success:
                    feedback = (admission, now, saturated)
                elif current and saturated and not self._fixed:
                    self._record_success(admission.started, now, 1)
            self._condition.notify_all()
            return feedback

    def record_result(
        self, feedback, tokens: int, *, estimated: bool = False, accepted: float = 1.0
    ):
        if feedback is None:
            return
        admission, ended, saturated = feedback
        with self._condition:
            self._tokens += tokens
            accepted_tokens = round(tokens * accepted)
            self._accepted_tokens += accepted_tokens
            if estimated:
                self._estimated_tokens += tokens
            now = time.monotonic()
            self._expire_tokens(now)
            self._recent_tokens.append((now, tokens))
            if (
                saturated
                and admission.generation == self._generation
                and not self._fixed
            ):
                self._record_success(admission.started, ended, accepted_tokens)
                self._condition.notify_all()

    def _decrease(self, reason: str) -> None:
        self._recovering = True
        self._slow_windows = 0
        self._growth_after = time.monotonic() + min(10.0, self._reference or 0.15)
        minimum = 1 if reason == "HTTP 429" else min(2, self.limit)
        self._resize(
            self.limit if self._fixed else max(minimum, self.limit // 2), reason
        )

    def _record_success(self, started: float, ended: float, tokens: int) -> None:
        self._window_started = (
            min(started, self._window_started)
            if self._window_started is not None
            else started
        )
        self._window_tokens += tokens
        self._window_ended = max(ended, self._window_ended)
        self._samples.append(ended - started)
        if len(self._samples) < min(self.limit, 8):
            return

        self._startup_probing = False
        observed = median(self._samples)
        rate = self._window_tokens / max(
            0.001, self._window_ended - self._window_started
        )
        self._window_started = None
        self._window_ended = 0.0
        self._window_tokens = 0
        self._samples.clear()
        if self._reference is None or self.limit <= 2:
            self._reference = observed
            self._reference_rate = rate
        elif observed > self._reference * 1.75 and rate < self._reference_rate * 0.85:
            self._slow_windows += 1
            if self._slow_windows >= 2:
                self._decrease("slower replies and lower token throughput")
            return
        else:
            if (
                rate <= self._reference_rate * 1.05
                and observed > self._reference * 1.15
            ):
                self._growth_after = max(
                    self._growth_after, ended + min(10, observed * 2)
                )
            self._reference = min(observed, self._reference * 1.04)
            self._reference_rate = 0.75 * self._reference_rate + 0.25 * rate

        self._slow_windows = 0
        self._limited_waves = 0
        # Recover the sending rate more slowly than the number of in-flight
        # requests after a provider limit, so a short success burst cannot undo it.
        self._spacing *= 0.9
        if (
            rate > 0
            and (self._waiting or self._dispatch_waiting)
            and self.limit < self._maximum
            and ended >= self._growth_after
        ):
            step = 1 if self._recovering else max(1, self.limit // 2)
            self._resize(
                min(self._maximum, self.limit + step), "healthy saturated window"
            )

    def _resize(self, limit: int, reason: str) -> None:
        self._set_limit(limit, reason)
        self._generation += 1
        self._samples.clear()
        self._window_tokens = 0
        self._window_started = None
        self._window_ended = 0.0
        self._recent_health.clear()

    def _set_limit(self, limit: int, reason: str) -> None:
        previous = self.limit
        self.limit = limit
        if previous != limit:
            self._limit_changes.append(
                {"from": previous, "to": limit, "reason": reason}
            )
            logger.info("API concurrency %d -> %d (%s)", previous, limit, reason)
