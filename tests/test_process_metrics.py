from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

import psutil

from scripts.benchmark import RequestResult, SAMPLE, WARMUP_REPETITIONS, run_api
from scripts.process_metrics import ProcessTree


def _process(pid: int, cpu: float, rss: int) -> Mock:
    process = Mock()
    process.pid = pid
    process.cpu_percent.return_value = cpu
    process.memory_info.return_value.rss = rss
    return process


class ProcessTreeTests(unittest.TestCase):
    @patch("scripts.process_metrics.psutil.Process")
    def test_tree_sums_cpu_and_rss_over_descendants(self, process_factory: Mock) -> None:
        root = _process(10, 5.0, 1_000)
        workers = [_process(11, 60.0, 2_000), _process(12, 40.0, 3_000)]
        root.children.return_value = workers
        process_factory.return_value = root

        tree = ProcessTree(10)

        self.assertEqual(tree.pids, [10, 11, 12])
        self.assertEqual(tree.cpu_percent(), 105.0)
        self.assertEqual(tree.memory_info().rss, 6_000)
        root.children.assert_called_once_with(recursive=True)

    @patch("scripts.process_metrics.psutil.Process")
    def test_vanished_process_is_ignored(self, process_factory: Mock) -> None:
        root = _process(10, 5.0, 1_000)
        gone = _process(11, 0.0, 0)
        gone.cpu_percent.side_effect = psutil.NoSuchProcess(11)
        gone.memory_info.side_effect = psutil.NoSuchProcess(11)
        root.children.return_value = [gone]
        process_factory.return_value = root

        tree = ProcessTree(10)

        self.assertEqual(tree.cpu_percent(), 5.0)
        self.assertEqual(tree.memory_info().rss, 1_000)


class RunApiTreeTests(unittest.TestCase):
    @patch(
        "scripts.benchmark.request_api",
        side_effect=[RequestResult(1.0, False)] * WARMUP_REPETITIONS
        + [RequestResult(2.0, False)],
    )
    @patch("scripts.benchmark.ProcessTree")
    @patch("scripts.benchmark.psutil.Process")
    def test_run_api_measures_the_whole_tree_when_requested(
        self, process_factory: Mock, tree_factory: Mock, _request_api: Mock
    ) -> None:
        client = Mock()
        client.cpu_percent.side_effect = [None, 20.0]
        client.memory_info.return_value.rss = 1024 * 1024
        process_factory.return_value = client
        tree = Mock()
        tree.cpu_percent.side_effect = [0.0, 180.0]
        tree.memory_info.return_value.rss = 300 * 1024 * 1024
        tree_factory.return_value = tree

        result = run_api(
            "http://example.test/predict",
            [SAMPLE],
            repetitions=1,
            concurrency=1,
            timeout=1.0,
            server_pid=99,
            server_tree=True,
        )

        tree_factory.assert_called_once_with(99)
        self.assertEqual(result.server_cpu_percent, 180.0)
        self.assertEqual(result.server_memory_peak_mb, 300.0)


if __name__ == "__main__":
    unittest.main()
