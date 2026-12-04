import threading
import time

from pdf2zh_next.translator.base_rate_limiter import BaseRateLimiter


class QPSRateLimiter(BaseRateLimiter):
    """
    A rate limiter using the leaky bucket algorithm to ensure a smooth, constant rate of requests.
    This implementation is thread-safe and robust against system clock changes.
    """

    def __init__(self, max_qps: int):
        if max_qps <= 0:
            raise ValueError("max_qps must be a positive number")
        self.max_qps = max_qps
        self.min_interval = 1.0 / max_qps
        self.lock = threading.Condition()
        # Use monotonic time to prevent issues with system time changes
        self.next_request_time = time.monotonic()
        # A 429 pauses every worker, otherwise concurrent retries form a herd.
        self.cooldown_until = 0.0

    def wait(self, _rate_limit_params: dict = None):
        """
        Blocks until the next request can be processed, ensuring the rate limit is not exceeded.
        """
        with self.lock:
            while True:
                now = time.monotonic()
                target = max(self.next_request_time, self.cooldown_until)
                if target <= now:
                    # The limiter is idle or our turn has arrived.
                    self.next_request_time = now + self.min_interval
                    return
                self.lock.wait(target - now)

    def report_rate_limited(self, retry_after: float | None = None):
        """Pause every worker after the provider rejects a request with 429."""
        with self.lock:
            pause = 1.0
            if retry_after is not None and retry_after > 0:
                pause = min(retry_after, 60.0)
            self.cooldown_until = max(self.cooldown_until, time.monotonic() + pause)
            self.lock.notify_all()

    def set_max_qps(self, max_qps: int):
        """
        Updates the maximum queries per second. This operation is thread-safe.
        """
        if max_qps <= 0:
            raise ValueError("max_qps must be a positive number")
        with self.lock:
            self.max_qps = max_qps
            self.min_interval = 1.0 / max_qps
            self.lock.notify_all()
