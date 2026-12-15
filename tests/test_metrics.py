from __future__ import annotations

import unittest
from unittest.mock import patch

from app import main


class MetricsTests(unittest.TestCase):
    def test_latency_percentiles_use_a_bounded_recent_window(self) -> None:
        with (
            patch.object(main, "_prediction_requests_total", 1005),
            patch.object(main, "_prediction_errors_total", 0),
            patch.object(main, "_model_latency_total_ms", 1005.0),
            patch.object(
                main,
                "_model_latency_samples",
                [float(value) for value in range(1, 1001)],
            ),
        ):
            response = main.metrics()

        self.assertEqual(response.model_latency_samples, 1000)
        self.assertEqual(response.model_latency_average_ms, 1.0)
        self.assertAlmostEqual(response.model_latency_p50_ms, 500.5)
        self.assertAlmostEqual(response.model_latency_p95_ms, 950.05)
        self.assertAlmostEqual(response.model_latency_p99_ms, 990.01)

    def test_empty_latency_window_reports_zero_percentiles(self) -> None:
        with (
            patch.object(main, "_prediction_requests_total", 0),
            patch.object(main, "_prediction_errors_total", 0),
            patch.object(main, "_model_latency_total_ms", 0.0),
            patch.object(main, "_model_latency_samples", []),
        ):
            response = main.metrics()

        self.assertEqual(response.model_latency_samples, 0)
        self.assertEqual(response.model_latency_p50_ms, 0.0)
        self.assertEqual(response.model_latency_p95_ms, 0.0)
        self.assertEqual(response.model_latency_p99_ms, 0.0)


if __name__ == "__main__":
    unittest.main()
