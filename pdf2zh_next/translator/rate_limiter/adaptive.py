"""Adaptive admission for all HTTP attempts made by one translator."""

import logging
import time
from collections import deque
from math import ceil
from statistics import median
from threading import Condition
from threading import Event
from typing import NamedTuple

logger = logging.getLogger(__name__)
MAX_ADAPTIVE_REQUESTS = 32
_STARTUP_PROBE_INTERVAL = 2.0
_STARTUP_PROBE_LIMIT = 4
_CONGESTION_ERRORS = frozenset({None, 408, 500, 502, 503, 504})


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
        self.limit = maximum if fixed else min(2, maximum)
        self._fixed = fixed
        self._stopped = Event()
        self._stop_reason = ""
        self._active = 0
        self._waiting = 0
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
        self._server_errors = self._transport_errors = 0
        self._tokens = self._estimated_tokens = 0
        self._accepted_tokens = 0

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
        self._stopped.wait(delay)
        self.raise_if_stopped()

    def count_retry(self) -> None:
        with self._condition:
            self._retries += 1

    def count_fallback(self) -> None:
        with self._condition:
            self._fallbacks += 1

    def count_truncation(self) -> None:
        with self._condition:
            self._truncated += 1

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
                "waiting": self._waiting,
                "limit": self.limit,
                "capacity": self.maximum,
                "peak_in_flight": self._peak,
                "peak_waiting": self._peak_waiting,
                "attempts": self._attempts,
                "failed_attempts": self._failures_total,
                "http_429": self._rate_limits,
                "http_5xx": self._server_errors,
                "transport_errors": self._transport_errors,
                "retries": self._retries,
                "fallback_requests": self._fallbacks,
                "truncated_responses": self._truncated,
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

    def acquire(self) -> Admission:
        with self._condition:
            self.raise_if_stopped()
            self._waiting += 1
            ticket = object()
            self._queue.append(ticket)
            try:
                while True:
                    self.raise_if_stopped()
                    self._peak_waiting = max(
                        self._peak_waiting,
                        self._waiting - int(self._active < self.limit),
                    )
                    if self._queue[0] is not ticket:
                        self._condition.wait()
                        continue
                    now = time.monotonic()
                    ready_at = max(
                        self._cooldown_until,
                        self._last_start + self._spacing,
                    )
                    probing = self._active >= self.limit
                    if probing:
                        if not self._startup_probing or self.limit >= min(
                            _STARTUP_PROBE_LIMIT, self._maximum
                        ):
                            self._condition.wait()
                            continue
                        ready_at = max(
                            ready_at, self._last_start + _STARTUP_PROBE_INTERVAL
                        )
                    delay = ready_at - now
                    if delay > 0:
                        self._condition.wait(min(delay, 60.0))
                        continue
                    if probing:
                        # Keep feedback from the original requests in this window.
                        self._set_limit(
                            self.limit + 1, "startup probe with queued work"
                        )
                    if not self._active:
                        self._busy_since = now
                    self._active += 1
                    self._attempts += 1
                    if self._first_request is None:
                        self._first_request = now
                    self._peak = max(self._peak, self._active)
                    self._last_start = now
                    return Admission(self._generation, now)
            finally:
                self._waiting -= 1
                self._queue.remove(ticket)
                self._condition.notify_all()

    def release(
        self,
        admission: Admission,
        *,
        status: int | None,
        retry_after: float | None = None,
        defer_success: bool = False,
    ):
        with self._condition:
            saturated = self._waiting > 0 or self._active >= self.limit
            self._active -= 1
            if not self._active:
                self._busy_since = None
            now = time.monotonic()
            self._last_completion = now
            self._peak_waiting = max(self._peak_waiting, self._waiting)
            self._latencies.append(now - admission.started)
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
            and self._waiting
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
