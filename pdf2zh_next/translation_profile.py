"""Measure desktop translation passes at the established progress boundary."""

import time
from threading import Event
from threading import Thread

import psutil


class TranslationProfile:
    def __init__(self, pages):
        self._started = time.monotonic()
        self._pages = pages
        self._active_stages = {}
        self._stages = []
        self._process = psutil.Process()
        self._peak_rss = 0
        self._stop = Event()
        self._sampler = Thread(
            target=self._sample_rss, name="translation-rss", daemon=True
        )
        self._sampler.start()

    def _sample_rss(self):
        while True:
            try:
                processes = [self._process, *self._process.children(recursive=True)]
            except psutil.Error:
                processes = [self._process]
            rss = 0
            for process in processes:
                try:
                    rss += process.memory_info().rss
                except psutil.Error:
                    continue
            self._peak_rss = max(self._peak_rss, rss)
            if self._stop.wait(0.25):
                return

    def observe(self, event):
        kind = event["type"]
        stage = event.get("stage")
        if kind == "progress_start":
            self._active_stages[stage] = time.monotonic()
        elif kind == "progress_end" and stage in self._active_stages:
            self._stages.append(
                (stage, time.monotonic() - self._active_stages.pop(stage))
            )

    def snapshot(self):
        now = time.monotonic()
        elapsed = now - self._started
        return {
            "seconds": round(elapsed, 3),
            "pages": self._pages,
            "seconds_per_page": round(elapsed / self._pages, 3)
            if self._pages
            else None,
            "peak_process_tree_rss_bytes": self._peak_rss,
            "stages": [
                {"name": stage, "seconds": round(seconds, 3)}
                for stage, seconds in self._stages
            ],
            "active_stages": [
                {"name": stage, "seconds": round(now - started, 3)}
                for stage, started in self._active_stages.items()
            ],
        }

    def close(self):
        self._stop.set()
        self._sampler.join()
