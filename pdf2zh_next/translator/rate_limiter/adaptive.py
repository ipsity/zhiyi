"""Adaptive admission for all HTTP attempts made by one translator."""

import logging
import time
from collections import deque
from math import ceil
from statistics import median
from threading import Condition
from typing import NamedTuple

logger = logging.getLogger(__name__)
MAX_ADAPTIVE_REQUESTS = 32
_STARTUP_PROBE_INTERVAL = 2.0
_STARTUP_PROBE_LIMIT = 4


class Admission(NamedTuple):
    generation: int
    started: float


class AdaptiveLimiter:
    def __init__(
        self, maximum: int = MAX_ADAPTIVE_REQUESTS, qps: int | None = None
    ) -> None:
        self._condition = Condition()
        self._maximum = maximum
        self.limit = min(2, maximum)
        self._active = 0
        self._waiting = 0
        self._generation = 0
        self._cooldown_until = 0.0
        self._last_start = float("-inf")
        self._busy_since = None
        self._last_response = None
        self._startup_probing = True
        self._spacing = 0.0
        self._samples: list[float] = []
        self._reference: float | None = None
        self._slow_windows = 0
        self._limited_waves = 0
        self._recovering = False
        self._failures = 0
        self._window_started = None
        self._window_units = 0
        self._reference_rate = None
        self._queue = deque()
        self._minimum_spacing = 1 / qps if qps else 0.0

    def snapshot(self):
        with self._condition:
            now = time.monotonic()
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
                "seconds_since_response": idle,
                "cooldown_seconds": ceil(max(0, self._cooldown_until - now)),
            }

    def acquire(self) -> Admission:
        with self._condition:
            self._waiting += 1
            ticket = object()
            self._queue.append(ticket)
            try:
                while True:
                    if self._queue[0] is not ticket:
                        self._condition.wait()
                        continue
                    now = time.monotonic()
                    ready_at = max(
                        self._cooldown_until,
                        self._last_start + max(self._spacing, self._minimum_spacing),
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
            if status is not None:
                self._last_response = now
            current = admission.generation == self._generation
            feedback = None
            if status in (429, None, 503, 504):
                self._startup_probing = False
            if status == 429:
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
            elif current and status in (None, 503, 504):
                self._failures += 1
                if self._failures >= 3:
                    self._decrease("consecutive transport failures")
                    self._failures = 0
                    if self.limit == 1:
                        self._cooldown_until = max(self._cooldown_until, now + 2)
            elif status is not None and 200 <= status < 300:
                self._failures = 0
                if current and saturated:
                    if defer_success:
                        feedback = (admission, now)
                    else:
                        self._record_success(admission.started, now, 1)
            self._condition.notify_all()
            return feedback

    def record_result(self, feedback, units):
        if feedback is None:
            return
        admission, ended = feedback
        with self._condition:
            if admission.generation == self._generation:
                self._record_success(admission.started, ended, units)
                self._condition.notify_all()

    def _decrease(self, reason: str) -> None:
        self._recovering = True
        self._slow_windows = 0
        self._resize(max(1, self.limit // 2), reason)

    def _record_success(self, started: float, ended: float, units: int) -> None:
        self._window_started = (
            min(started, self._window_started)
            if self._window_started is not None
            else started
        )
        self._window_units += units
        self._samples.append(ended - started)
        if len(self._samples) < min(self.limit, 8):
            return

        self._startup_probing = False
        observed = median(self._samples)
        rate = self._window_units / max(0.001, ended - self._window_started)
        self._window_started = None
        self._window_units = 0
        self._samples.clear()
        if self._reference is None or self.limit <= 2:
            self._reference = observed
            self._reference_rate = rate
        elif observed > self._reference * 1.75 and rate < self._reference_rate * 0.85:
            self._slow_windows += 1
            if self._slow_windows >= 2:
                self._resize(max(2, self.limit // 2), "sustained response latency")
            return
        else:
            self._reference = min(observed, self._reference * 1.04)
            self._reference_rate = 0.75 * self._reference_rate + 0.25 * rate

        self._slow_windows = 0
        self._limited_waves = 0
        # Recover the sending rate more slowly than the number of in-flight
        # requests after a provider limit, so a short success burst cannot undo it.
        self._spacing *= 0.9
        if rate > 0 and self._waiting and self.limit < self._maximum:
            step = 1 if self._recovering else max(1, self.limit // 2)
            self._resize(
                min(self._maximum, self.limit + step), "healthy saturated window"
            )

    def _resize(self, limit: int, reason: str) -> None:
        self._set_limit(limit, reason)
        self._generation += 1
        self._samples.clear()
        self._window_units = 0
        self._window_started = None

    def _set_limit(self, limit: int, reason: str) -> None:
        previous = self.limit
        self.limit = limit
        if previous != limit:
            logger.info("API concurrency %d -> %d (%s)", previous, limit, reason)
