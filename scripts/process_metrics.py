from __future__ import annotations

import threading

import psutil


class PeakRssSampler:
    def __init__(
        self,
        process: psutil.Process,
        interval_seconds: float = 0.005,
    ) -> None:
        self.process = process
        self.interval_seconds = interval_seconds
        self.peak_rss_bytes = process.memory_info().rss
        self._stop_event = threading.Event()
        self._error: psutil.Error | None = None
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self._stop_event.wait(self.interval_seconds):
            try:
                self.peak_rss_bytes = max(
                    self.peak_rss_bytes,
                    self.process.memory_info().rss,
                )
            except psutil.Error as error:
                self._error = error
                self._stop_event.set()
                return

    def __enter__(self) -> PeakRssSampler:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop_event.set()
        self._thread.join()
        self.peak_rss_bytes = max(
            self.peak_rss_bytes,
            self.process.memory_info().rss,
        )
        if self._error is not None:
            raise self._error
