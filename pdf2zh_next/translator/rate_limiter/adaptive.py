"""Adaptive admission for all HTTP attempts made by one translator."""

import hashlib
import logging
import re
import time
from collections import deque
from dataclasses import dataclass
from math import ceil
from statistics import median
from threading import Condition
from threading import Event
from threading import Lock
from typing import NamedTuple
from weakref import WeakValueDictionary

logger = logging.getLogger(__name__)
MAX_ADAPTIVE_REQUESTS = 32
_INITIAL_CONCURRENCY = 4


class Admission(NamedTuple):
    generation: int
    started: float


@dataclass
class _QuotaWindow:
    remaining: int
    resets_at: float
    capacity: int
    interval: float


class _SharedCooldown:
    def __init__(self):
        self.until = 0.0


_scope_lock = Lock()
_scope_states = WeakValueDictionary()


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
        self._active_tokens = 0
        self._dispatch_admissions = 0
        self._quota_windows = {}
        self._waiting = 0
        self._dispatch_waiting = self._peak_dispatch_waiting = 0
        self._workers = self._peak_workers = 0
        self._retry_wait = 0.0
        self._fallback_time = 0.0
        self._dispatch_wait = self._admission_wait = self._network_time = 0.0
        self._batch_requests = self._batch_input_tokens = 0
        self._stable_limit = None
        self._generation = 0
        self._scopes = {
            name: _SharedCooldown() for name in ("api-key", "model", "account")
        }
        self._busy_since = None
        self._last_response = None
        self._successes = 0
        self._consecutive_429 = 0
        self._unscoped_429 = deque()
        self._transient_failures = deque()
        self._inferred_shared_rate_limits = 0
        self._latency_ewma = None
        self._latency_baseline = None
        self._first_request = None
        self._last_completion = None
        self._latencies = deque(maxlen=128)
        self._limit_changes = deque(maxlen=128)
        self._attempts = self._failures_total = self._peak = self._peak_waiting = 0
        self._rate_limits = self._retries = self._fallbacks = 0
        self._truncated = 0
        self._batch_truncated = 0
        self._request_rate_limits = self._shared_rate_limits = 0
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

    def configure_target(self, endpoint: str, api_key: str, model: str) -> None:
        # Never retain credentials in diagnostics or registry keys.
        credential = hashlib.sha256(api_key.encode()).hexdigest()
        with _scope_lock:
            for scope in self._scopes:
                key = (
                    endpoint.rstrip("/"),
                    credential,
                    model if scope == "model" else "",
                    scope,
                )
                state = _scope_states.get(key)
                if state is None:
                    state = _SharedCooldown()
                    _scope_states[key] = state
                self._scopes[scope] = state

    def _shared_ready_at(self):
        with _scope_lock:
            return max(state.until for state in self._scopes.values())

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

    def try_start(
        self, tokens: int, wait: float = 0.0
    ) -> tuple[Admission | None, float]:
        """Make one nonblocking admission decision for the document scheduler."""
        with self._condition:
            self.raise_if_stopped()
            now = time.monotonic()
            self._validate_quota_cost(tokens, now)
            delay = self._ready_at(now, tokens) - now
            if delay > 0:
                return None, delay
            self._dispatch_admissions += 1
            self._dispatch_wait += wait
            return self._begin(now, now, tokens), 0.0

    def _validate_quota_cost(self, tokens: int, now: float) -> None:
        for resource, window in self._quota_windows.items():
            if (
                resource != "requests"
                and window.resets_at > now
                and tokens > window.capacity
            ):
                raise ValueError(
                    f"Request requires {tokens} tokens, exceeding the provider's "
                    f"{resource} window capacity of {window.capacity}; split the task."
                )

    def _ready_at(self, now: float, tokens: int):
        if self._active >= self.limit:
            return float("inf")
        ready_at = max(now, self._shared_ready_at())
        for resource, window in tuple(self._quota_windows.items()):
            if window.resets_at <= now:
                del self._quota_windows[resource]
                continue
            cost = 1 if resource == "requests" else tokens
            reserved = self._active if resource == "requests" else self._active_tokens
            if window.remaining - reserved < cost:
                ready_at = max(ready_at, window.resets_at)
        return ready_at

    def _observe_quota(self, headers, now: float) -> set[str]:
        observed = set()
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
            resets_at = now + delay
            previous = self._quota_windows.get(resource)
            if (
                previous is not None
                and previous.resets_at > now
                and abs(previous.resets_at - resets_at)
                <= max(1.0, min(previous.interval, delay) * 0.1)
            ):
                # Responses can arrive out of order. Never let an older,
                # higher remaining count refill the same provider window.
                remaining = min(remaining, previous.remaining)
                resets_at = max(resets_at, previous.resets_at)
            self._quota_windows[resource] = _QuotaWindow(
                remaining, resets_at, capacity, delay
            )
            observed.add(resource)
        return observed

    def record_batch_request(self, tokens: int) -> None:
        with self._condition:
            self._batch_requests += 1
            self._batch_input_tokens += tokens

    def snapshot(self):
        with self._condition:
            now = time.monotonic()
            for resource, window in tuple(self._quota_windows.items()):
                if window.resets_at <= now:
                    del self._quota_windows[resource]
            quota_wait = max(
                (
                    window.resets_at - now
                    for window in self._quota_windows.values()
                    if window.remaining <= 0 and window.resets_at > now
                ),
                default=0.0,
            )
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
                "quota_wait_seconds": round(quota_wait, 3),
                "quota_remaining": {
                    resource: window.remaining
                    for resource, window in self._quota_windows.items()
                },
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
                "http_429_request_scope": self._request_rate_limits,
                "http_429_shared_scope": self._shared_rate_limits,
                "http_429_inferred_shared": self._inferred_shared_rate_limits,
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
                "cooldown_seconds": ceil(max(0, self._shared_ready_at() - now)),
                "cooldown_scopes": [
                    scope for scope, state in self._scopes.items() if state.until > now
                ],
            }

    def acquire(self, tokens: int = 1) -> Admission:
        """Compatibility for separate translator calls outside the Rust document loop."""
        queued_at = time.monotonic()
        with self._condition:
            self._waiting += 1
            try:
                while True:
                    self.raise_if_stopped()
                    now = time.monotonic()
                    self._validate_quota_cost(tokens, now)
                    delay = self._ready_at(now, tokens) - now
                    if delay <= 0:
                        return self._begin(now, queued_at, tokens)
                    self._peak_waiting = max(self._peak_waiting, self._waiting)
                    self._condition.wait(min(delay, 60))
            finally:
                self._waiting -= 1

    def _begin(self, now, queued_at, tokens):
        if not self._active:
            self._busy_since = now
        self._active += 1
        self._active_tokens += tokens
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
        rate_limit_scope: str = "request",
    ):
        with self._condition:
            self._active -= 1
            self._active_tokens -= reserved_tokens
            if not self._active:
                self._busy_since = None
            now = time.monotonic()
            observed = self._observe_quota(quota_headers, now) if quota_headers else set()
            for resource, window in self._quota_windows.items():
                if resource not in observed:
                    consumed = 1 if resource == "requests" else reserved_tokens
                    window.remaining = max(0, window.remaining - consumed)
            self._last_completion = now
            self._peak_waiting = max(self._peak_waiting, self._waiting)
            latency = max(0.0, now - admission.started)
            self._latencies.append(latency)
            self._network_time += latency
            self._latency_ewma = (
                latency
                if self._latency_ewma is None
                else 0.2 * latency + 0.8 * self._latency_ewma
            )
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
                scope = rate_limit_scope
                shared_scope = scope in {"api-key", "model", "account"}
                if not shared_scope:
                    self._request_rate_limits += 1
                if scope == "request":
                    self._unscoped_429.append(now)
                    while self._unscoped_429 and now - self._unscoped_429[0] > 10:
                        self._unscoped_429.popleft()
                    if len(self._unscoped_429) >= 3:
                        # Providers often omit scope headers. A short burst of
                        # unscoped 429s is stronger evidence of a shared limit
                        # than any single response.
                        scope = "model"
                        shared_scope = True
                        self._inferred_shared_rate_limits += 1
                if shared_scope:
                    self._shared_rate_limits += 1
                    cooldown = (
                        retry_after
                        if retry_after is not None
                        else min(60.0, float(1 << min(self._consecutive_429, 6)))
                    )
                    if not self._stopped.is_set():
                        with _scope_lock:
                            state = self._scopes[scope]
                            state.until = max(state.until, now + cooldown)
                        self._on_congestion(admission, "HTTP 429", rate_limited=True)
            elif status is None or status >= 500:
                self._transient_failures.append(now)
                while self._transient_failures and now - self._transient_failures[0] > 10:
                    self._transient_failures.popleft()
                if len(self._transient_failures) >= 3 and not self._stopped.is_set():
                    cooldown = max(
                        retry_after or 0.0,
                        min(30.0, float(1 << min(len(self._transient_failures) - 3, 4))),
                    )
                    with _scope_lock:
                        state = self._scopes["model"]
                        state.until = max(state.until, now + cooldown)
                    self._on_congestion(admission, "HTTP 5xx/transport")
            elif successful and not track_result:
                self._on_success(admission)
            self._condition.notify_all()
            return admission if successful and track_result else None

    def _on_success(self, admission: Admission) -> None:
        if admission.generation != self._generation or self._stopped.is_set():
            return
        self._consecutive_429 = 0
        self._unscoped_429.clear()
        self._transient_failures.clear()
        latency_healthy = True
        if self._latency_ewma is not None:
            if self._latency_baseline is None:
                self._latency_baseline = max(self._latency_ewma, 0.001)
            elif self._latency_ewma <= self._latency_baseline * 1.25:
                self._latency_baseline = (
                    0.9 * self._latency_baseline + 0.1 * self._latency_ewma
                )
            else:
                latency_healthy = False
        if not self._fixed and self.limit < self._maximum:
            if not latency_healthy:
                self._successes = 0
                return
            self._successes = min(self.limit, self._successes + 1)
            if (
                self._waiting or self._dispatch_waiting
            ) and self._successes >= self.limit:
                self._stable_limit = self.limit
                self._successes = 0
                self._set_limit(
                    min(self._maximum, self.limit + 1),
                    "healthy concurrency-sized success window",
                )

    def _on_congestion(
        self,
        admission: Admission,
        reason: str,
        *,
        rate_limited: bool = False,
    ) -> None:
        # Ignore late responses from requests admitted before a congestion
        # event; they must not erase the reduction or refill its success window.
        if admission.generation != self._generation:
            return
        self._generation += 1
        self._successes = 0
        if rate_limited:
            self._consecutive_429 += 1
        if not self._fixed:
            target = max(1, min(self.limit - 1, (7 * self.limit + 9) // 10))
            if self._stable_limit is not None and self._stable_limit < self.limit:
                target = self._stable_limit
            self._stable_limit = None
            self._set_limit(target, reason)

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
