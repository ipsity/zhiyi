"""Feed the BabelDOC callback executor from the shared HTTP admission budget."""

import time
from collections import deque
from concurrent.futures import Future
from threading import Thread

from pdf2zh_next.translator.rate_limiter.adaptive import dispatch_reservation


class DocumentDispatch:
    def __init__(self, executor, admission, estimator=None):
        self.executor = executor
        self._admission = admission
        self._condition = admission.condition
        self.estimator = estimator
        self._queues = (deque(), deque())
        self._running = 0
        self._fallback_streak = 0
        self._closed = False
        self._coordinator = Thread(
            target=self._dispatch, name="babeldoc-dispatch", daemon=True
        )
        self._coordinator.start()

    def submit(self, lane, invoke, tokens=1):
        future = Future()
        with self._condition:
            if self._closed:
                raise RuntimeError("BabelDOC dispatcher is closed")
            if sum(map(len, self._queues)) >= 2 * self._admission.maximum:
                raise RuntimeError("BabelDOC exceeded its pending callback capacity")
            self._queues[lane].append((time.monotonic(), invoke, future, tokens))
            self._condition.notify_all()
        return future

    def _dispatch(self):
        batches, fallbacks = self._queues
        while True:
            with self._condition:
                waiting = len(batches) + len(fallbacks)
                try:
                    self._admission.dispatch_state(waiting, self._running)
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
                if self._running >= self._admission.maximum:
                    self._condition.wait()
                    continue
                order = (1, 0) if self._fallback_streak < 3 else (0, 1)
                delays = []
                for lane in order:
                    queue = self._queues[lane]
                    if not queue:
                        continue
                    queued_at, invoke, future, tokens = queue[0]
                    try:
                        reservation = (
                            self._admission.try_reserve(tokens)
                            if tokens is not None
                            else None
                        )
                    except ValueError as error:
                        queue.popleft()
                        future.set_exception(error)
                        break
                    if tokens is not None and reservation is None:
                        delay = self._admission.reservation_delay(tokens)
                        if delay is not None:
                            delays.append(delay)
                        continue
                    queue.popleft()
                    self._fallback_streak = self._fallback_streak + 1 if lane else 0
                    self._running += 1
                    self._admission.dispatch_state(waiting - 1, self._running)
                    self._admission.record_dispatch(time.monotonic() - queued_at)
                    self.executor.submit(self._run, invoke, future, reservation)
                    break
                else:
                    self._condition.wait(timeout=min(delays) if delays else None)
        for _, _, future, _ in pending:
            future.cancel()

    def _run(self, invoke, future, reservation):
        token = dispatch_reservation.set(reservation)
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
            dispatch_reservation.reset(token)
            self._admission.discard_reservation(reservation)
            with self._condition:
                self._running -= 1
                self._condition.notify_all()

    def shutdown(self, wait=True):
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        self._coordinator.join()
        self.executor.shutdown(wait=wait)


class DispatchLane:
    def __init__(self, dispatch, lane):
        self.dispatch = dispatch
        self._lane = lane

    def submit(self, invoke):
        return self.dispatch.submit(self._lane, invoke)

    def submit_translation(self, invoke, method, args, kwargs):
        tokens = (
            self.dispatch.estimator(method, args, kwargs)
            if self.dispatch.estimator
            else 1
        )
        return self.dispatch.submit(self._lane, invoke, tokens)

    def shutdown(self, wait=True):
        self.dispatch.shutdown(wait=wait)
