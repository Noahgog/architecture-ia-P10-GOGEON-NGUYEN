from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

from scripts.monitoring_smoke import run_monitoring_smoke


class MonitoringSmokeTests(unittest.TestCase):
    @patch("scripts.monitoring_smoke.requests.post")
    @patch("scripts.monitoring_smoke.requests.get")
    def test_controlled_validation_failures_trigger_error_rate_alert(
        self,
        get: Mock,
        post: Mock,
    ) -> None:
        before = Mock()
        before.json.return_value = {
            "prediction_requests_total": 10,
            "prediction_errors_total": 0,
        }
        after = Mock()
        after.json.return_value = {
            "prediction_requests_total": 15,
            "prediction_errors_total": 5,
        }
        get.side_effect = [before, after]
        post.return_value.status_code = 422

        result = run_monitoring_smoke("http://example.test/")

        self.assertEqual(result["request_delta"], 5)
        self.assertEqual(result["error_delta"], 5)
        self.assertEqual(result["error_rate"], 1.0)
        self.assertTrue(result["alert_triggered"])
        self.assertEqual(post.call_count, 5)


if __name__ == "__main__":
    unittest.main()
