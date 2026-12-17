from __future__ import annotations

import threading
from types import SimpleNamespace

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


class ProcessTree:
    """Un processus et tous ses descendants, vus comme un seul processus.

    Avec ``uvicorn --workers N``, le serveur est un arbre : (lanceur du venv
    sous Windows), superviseur, puis N workers. ``cpu_percent`` additionne le
    CPU de tous les processus (100 % = un cœur) et ``memory_info().rss``
    additionne leur RSS. L'arbre est figé à la construction : les workers
    doivent déjà être démarrés.
    """

    def __init__(self, root_pid: int) -> None:
        root = psutil.Process(root_pid)
        self.processes = [root, *root.children(recursive=True)]

    @property
    def pids(self) -> list[int]:
        return [process.pid for process in self.processes]

    def cpu_percent(self) -> float:
        total = 0.0
        for process in self.processes:
            try:
                total += process.cpu_percent() or 0.0
            except psutil.NoSuchProcess:
                pass
        return total

    def memory_info(self) -> SimpleNamespace:
        rss = 0
        for process in self.processes:
            try:
                rss += process.memory_info().rss
            except psutil.NoSuchProcess:
                pass
        return SimpleNamespace(rss=rss)
