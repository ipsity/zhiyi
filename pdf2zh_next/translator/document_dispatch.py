"""Feed the BabelDOC callback executor from the shared HTTP admission budget."""

import time
from collections import deque
from concurrent.futures import Future
from threading import Condition
from threading import Thread


class DocumentDispatch:
    def __init__(self, executor, admission):
        self.executor = executor
        self._admission = admission
        self._condition = Condition()
        self._queues = (deque(), deque())
        self._running = 0
        self._fallback_streak = 0
        self._closed = False
        self._coordinator = Thread(
            target=self._dispatch, name="babeldoc-dispatch", daemon=True
        )
        self._coordinator.start()

    def submit(self, lane, invoke):
        future = Future()
        with self._condition:
            if self._closed:
                raise RuntimeError("BabelDOC dispatcher is closed")
            if sum(map(len, self._queues)) >= 2 * self._admission.maximum:
                raise RuntimeError("BabelDOC exceeded its pending callback capacity")
            self._queues[lane].append((time.monotonic(), invoke, future))
            self._condition.notify()
        return future

    def _dispatch(self):
        batches, fallbacks = self._queues
        while True:
            with self._condition:
                waiting = len(batches) + len(fallbacks)
                try:
                    limit = self._admission.dispatch_limit(waiting, self._running)
                except RuntimeError:
                    self._closed = True
                    pending = [*batches, *fallbacks]
                    batches.clear()
                    fallbacks.clear()
                    break
                if not waiting:
                    if self._closed:
                        return
                    self._condition.wait()
                    continue
                if self._running >= limit:
                    # A cooldown or startup probe can expire without a worker finishing.
                    self._condition.wait(timeout=0.05)
                    continue
                if fallbacks and (not batches or self._fallback_streak < 3):
                    queued_at, invoke, future = fallbacks.popleft()
                    self._fallback_streak += 1
                else:
                    queued_at, invoke, future = batches.popleft()
                    self._fallback_streak = 0
                self._running += 1
                self._admission.record_dispatch(time.monotonic() - queued_at)
                self.executor.submit(self._run, invoke, future)
        for _, _, future in pending:
            future.cancel()

    def _run(self, invoke, future):
        try:
            if future.set_running_or_notify_cancel():
                try:
                    self._admission.raise_if_stopped()
                    result = invoke()
                except BaseException as error:
                    future.set_exception(error)
                else:
                    future.set_result(result)
        finally:
            with self._condition:
                self._running -= 1
                self._condition.notify()

    def shutdown(self, wait=True):
        with self._condition:
            self._closed = True
            self._condition.notify()
        self._coordinator.join()
        self.executor.shutdown(wait=wait)


class DispatchLane:
    def __init__(self, dispatch, lane):
        self.dispatch = dispatch
        self._lane = lane

    def submit(self, invoke):
        return self.dispatch.submit(self._lane, invoke)

    def shutdown(self, wait=True):
        self.dispatch.shutdown(wait=wait)
