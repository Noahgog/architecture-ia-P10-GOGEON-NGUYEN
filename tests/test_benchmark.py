from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

from scripts.benchmark import (
    SERVER_TIME_HEADER,
    WARMUP_REPETITIONS,
    SAMPLE,
    ApiRunResult,
    RequestResult,
    base_url_from,
    check_model_consistency,
    percentile,
    request_api,
    resolve_server_pid,
    run_api,
    summarize,
)

OK = RequestResult(api_ms=5.0, failed=False)
LOCAL_INFO = {
    "source": "artifact",
    "data_sha256": "data",
    "artifact_sha256": "artifact",
    "representative": True,
    "training_rows": 15890,
}


class BenchmarkTests(unittest.TestCase):
    def test_percentile_interpolates_between_samples(self) -> None:
        self.assertEqual(percentile([10.0, 20.0, 30.0], 0.50), 20.0)
        self.assertEqual(percentile([10.0, 20.0], 0.50), 15.0)
        self.assertEqual(percentile([10.0], 0.99), 10.0)

    def test_base_url_strips_predict_path(self) -> None:
        self.assertEqual(
            base_url_from("http://127.0.0.1:8001/predict"), "http://127.0.0.1:8001"
        )
        self.assertEqual(
            base_url_from("http://127.0.0.1:8001/predict/"), "http://127.0.0.1:8001"
        )

    def test_server_pid_comes_from_local_api_unless_overridden(self) -> None:
        info = {"pid": 4242}
        local = "http://127.0.0.1:8001/predict"
        self.assertEqual(resolve_server_pid(local, None, info), 4242)
        self.assertEqual(resolve_server_pid(local, 7, info), 7)
        self.assertIsNone(resolve_server_pid(local, None, info, disabled=True))
        self.assertIsNone(
            resolve_server_pid("http://api.example.test/predict", None, info)
        )

    @patch("scripts.benchmark.requests.post")
    def test_request_api_reads_server_and_model_times(self, post: Mock) -> None:
        post.return_value.status_code = 200
        post.return_value.headers = {SERVER_TIME_HEADER: "1.5"}
        post.return_value.json.return_value = {"model_latency_ms": 0.4}

        result = request_api("http://example.test/predict", [SAMPLE], 1.0)

        self.assertFalse(result.failed)
        self.assertEqual(result.server_ms, 1.5)
        self.assertEqual(result.server_model_ms, 0.4)
        self.assertGreaterEqual(result.api_ms, 0.0)

    @patch("scripts.benchmark.requests.post")
    def test_request_api_marks_http_errors_as_failed(self, post: Mock) -> None:
        post.return_value.status_code = 503
        result = request_api("http://example.test/predict", [SAMPLE], 1.0)
        self.assertTrue(result.failed)
        self.assertIsNone(result.server_ms)

    def test_summarize_decomposes_service_overhead(self) -> None:
        api_run = ApiRunResult(
            results=[
                RequestResult(api_ms=3.0, failed=False, server_ms=1.5, server_model_ms=0.5),
                RequestResult(api_ms=5.0, failed=False, server_ms=2.5, server_model_ms=0.5),
                RequestResult(api_ms=9.0, failed=True),
            ],
            wall_time_seconds=1.0,
            cpu_percent=10.0,
            memory_rss_mb=50.0,
            server_cpu_percent=None,
            server_memory_rss_mb=None,
            client_memory_peak_mb=60.0,
            server_memory_peak_mb=None,
        )

        row = summarize(4, [0.4, 0.6], api_run, requests_count=3, concurrency=1)

        self.assertEqual(row["decomposed_requests"], 2)
        self.assertEqual(row["server_model_median_ms"], 0.5)
        self.assertEqual(row["framework_overhead_median_ms"], 1.5)
        self.assertEqual(row["transport_overhead_median_ms"], 2.0)
        self.assertEqual(row["service_overhead_median_ms"], 3.5)
        self.assertEqual(row["api_median_ms"], 5.0)
        self.assertEqual(row["service_overhead_share_pct"], 70.0)
        self.assertEqual(row["error_rate"], round(1 / 3, 4))
        self.assertEqual(row["throughput_instances_s"], 12.0)

    @patch("scripts.benchmark.get_model_info")
    @patch("scripts.benchmark.requests.get")
    def test_consistency_rejects_a_different_server_model(
        self, get: Mock, local_info: Mock
    ) -> None:
        local_info.return_value.to_dict.return_value = LOCAL_INFO
        get.return_value.json.return_value = {**LOCAL_INFO, "data_sha256": "other"}

        with self.assertRaisesRegex(RuntimeError, "même modèle"):
            check_model_consistency("http://example.test", 1.0, False)

    @patch("scripts.benchmark.get_model_info")
    @patch("scripts.benchmark.requests.get")
    def test_consistency_rejects_demo_model_unless_allowed(
        self, get: Mock, local_info: Mock
    ) -> None:
        demo = {**LOCAL_INFO, "representative": False, "training_rows": 12}
        local_info.return_value.to_dict.return_value = demo
        get.return_value.json.return_value = demo

        with self.assertRaisesRegex(RuntimeError, "12 lignes"):
            check_model_consistency("http://example.test", 1.0, False)
        server_info, _ = check_model_consistency("http://example.test", 1.0, True)
        self.assertEqual(server_info["training_rows"], 12)

    @patch(
        "scripts.benchmark.request_api",
        side_effect=[OK] * WARMUP_REPETITIONS
        + [RequestResult(12.0, False), RequestResult(8.0, True)],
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

        result = run_api(
            "http://example.test/predict",
            [SAMPLE],
            repetitions=2,
            concurrency=1,
            timeout=1.0,
        )

        self.assertEqual(result.latencies, [12.0, 8.0])
        self.assertEqual(result.errors, 1)
        self.assertGreaterEqual(result.wall_time_seconds, 0.0)
        self.assertEqual(result.cpu_percent, 25.0)
        self.assertEqual(result.memory_rss_mb, 2.0)
        self.assertIsNone(result.server_cpu_percent)
        self.assertIsNone(result.server_memory_rss_mb)
        self.assertEqual(result.client_memory_peak_mb, 2.0)
        self.assertIsNone(result.server_memory_peak_mb)
        self.assertEqual(process.cpu_percent.call_count, 2)
        self.assertEqual(_request_api.call_count, WARMUP_REPETITIONS + 2)

    @patch(
        "scripts.benchmark.request_api",
        side_effect=[OK] * WARMUP_REPETITIONS + [RequestResult(2.0, False)],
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

        self.assertEqual((result.server_cpu_percent, result.server_memory_rss_mb), (35.0, 4.0))
        self.assertEqual(
            (result.client_memory_peak_mb, result.server_memory_peak_mb), (1.0, 4.0)
        )
        process_factory.assert_any_call(123)

    @patch("scripts.benchmark.request_api", return_value=RequestResult(1.0, True))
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
