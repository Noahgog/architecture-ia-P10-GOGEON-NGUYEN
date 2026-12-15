from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

from scripts.benchmark import SAMPLE, percentile, run_api


class BenchmarkTests(unittest.TestCase):
    def test_percentile_interpolates_between_samples(self) -> None:
        self.assertEqual(percentile([10.0, 20.0, 30.0], 0.50), 20.0)
        self.assertEqual(percentile([10.0, 20.0], 0.50), 15.0)
        self.assertEqual(percentile([10.0], 0.99), 10.0)

    @patch("scripts.benchmark.request_api", side_effect=[(12.0, False), (8.0, True)])
    @patch("scripts.benchmark.psutil.Process")
    def test_run_api_reports_process_resources(
        self,
        process_factory: Mock,
        _request_api: Mock,
    ) -> None:
        process = process_factory.return_value
        process.cpu_percent.side_effect = [None, 25.0]
        process.memory_info.return_value.rss = 2 * 1024 * 1024

        latencies, errors, wall_time, cpu_percent, memory_rss_mb = run_api(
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
        self.assertEqual(process.cpu_percent.call_count, 2)


if __name__ == "__main__":
    unittest.main()
