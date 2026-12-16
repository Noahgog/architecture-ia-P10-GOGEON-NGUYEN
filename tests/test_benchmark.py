from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

from scripts.benchmark import WARMUP_REPETITIONS, SAMPLE, percentile, run_api


class BenchmarkTests(unittest.TestCase):
    def test_percentile_interpolates_between_samples(self) -> None:
        self.assertEqual(percentile([10.0, 20.0, 30.0], 0.50), 20.0)
        self.assertEqual(percentile([10.0, 20.0], 0.50), 15.0)
        self.assertEqual(percentile([10.0], 0.99), 10.0)

    @patch(
        "scripts.benchmark.request_api",
        side_effect=[(5.0, False)] * WARMUP_REPETITIONS
        + [(12.0, False), (8.0, True)],
    )
    @patch("scripts.benchmark.psutil.Process")
    def test_run_api_reports_process_resources(
        self,
        process_factory: Mock,
        _request_api: Mock,
    ) -> None:
        process = process_factory.return_value
        process.cpu_percent.side_effect = [None, 25.0]
        process.memory_info.return_value.rss = 2 * 1024 * 1024

        (
            latencies,
            errors,
            wall_time,
            cpu_percent,
            memory_rss_mb,
            server_cpu_percent,
            server_memory_rss_mb,
            client_memory_peak_mb,
            server_memory_peak_mb,
        ) = run_api(
            "http://example.test/predict",
            [SAMPLE],
            repetitions=2,
            concurrency=1,
            timeout=1.0,
        )

        self.assertEqual(latencies, [12.0, 8.0])
        self.assertEqual(errors, 1)
        self.assertGreaterEqual(wall_time, 0.0)
        self.assertEqual(cpu_percent, 25.0)
        self.assertEqual(memory_rss_mb, 2.0)
        self.assertIsNone(server_cpu_percent)
        self.assertIsNone(server_memory_rss_mb)
        self.assertEqual(client_memory_peak_mb, 2.0)
        self.assertIsNone(server_memory_peak_mb)
        self.assertEqual(process.cpu_percent.call_count, 2)
        self.assertEqual(_request_api.call_count, WARMUP_REPETITIONS + 2)

    @patch(
        "scripts.benchmark.request_api",
        side_effect=[(1.0, False)] * WARMUP_REPETITIONS + [(2.0, False)],
    )
    @patch("scripts.benchmark.psutil.Process")
    def test_run_api_reports_server_resources_when_pid_is_supplied(
        self,
        process_factory: Mock,
        _request_api: Mock,
    ) -> None:
        client = Mock()
        client.cpu_percent.side_effect = [None, 20.0]
        client.memory_info.return_value.rss = 1024 * 1024
        server = Mock()
        server.cpu_percent.side_effect = [None, 35.0]
        server.memory_info.return_value.rss = 4 * 1024 * 1024
        process_factory.side_effect = [client, server]

        result = run_api(
            "http://example.test/predict",
            [SAMPLE],
            repetitions=1,
            concurrency=1,
            timeout=1.0,
            server_pid=123,
        )

        self.assertEqual(result[5:7], (35.0, 4.0))
        self.assertEqual(result[7:], (1.0, 4.0))
        process_factory.assert_any_call(123)

    @patch("scripts.benchmark.request_api", return_value=(1.0, True))
    def test_run_api_fails_explicitly_when_warmup_fails(self, _request_api: Mock) -> None:
        with self.assertRaisesRegex(RuntimeError, "warm-up request failed"):
            run_api(
                "http://example.test/predict",
                [SAMPLE],
                repetitions=1,
                concurrency=1,
                timeout=1.0,
            )


if __name__ == "__main__":
    unittest.main()
