from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from scripts.summarize_benchmarks import load_runs, render_svg, summarize_runs

FIELDS = {
    "requests": 200,
    "model_p50_ms": 2.0,
    "server_model_median_ms": 2.5,
    "framework_overhead_median_ms": 1.0,
    "transport_overhead_median_ms": 4.0,
    "service_overhead_median_ms": 5.0,
    "service_overhead_share_pct": 60.0,
    "api_p95_ms": 20.0,
    "api_p99_ms": 25.0,
    "throughput_instances_s": 50.0,
    "server_cpu_percent": 40.0,
    "error_rate": 0.0,
    "server_memory_peak_rss_mb": 180.0,
}


def write_run(path: Path, api_p50: float, throughput: float) -> None:
    row = {
        "batch_size": 1,
        "concurrency": 1,
        **FIELDS,
        "api_p50_ms": api_p50,
        "throughput_req_s": throughput,
    }
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=row.keys())
        writer.writeheader()
        writer.writerow(row)


class SummarizeBenchmarksTests(unittest.TestCase):
    def test_summary_uses_median_and_range_across_repetitions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for repetition, (p50, throughput) in enumerate(
                [(10.0, 50.0), (30.0, 40.0), (12.0, 60.0)], start=1
            ):
                write_run(folder / f"api_c1_r{repetition}.csv", p50, throughput)
            # Les mesures brutes ne doivent pas être prises pour des répétitions.
            write_run(folder / "api_c1_r1_raw.csv", 999.0, 999.0)

            summary = summarize_runs(load_runs(folder))

        self.assertEqual(len(summary), 1)
        entry = summary[0]
        self.assertEqual(entry["repetitions"], 3)
        self.assertEqual(entry["api_p50_ms"], 12.0)
        self.assertEqual((entry["api_p50_ms_min"], entry["api_p50_ms_max"]), (10.0, 30.0))
        self.assertEqual(entry["throughput_req_s"], 50.0)
        svg = render_svg(summary, "Titre")
        self.assertIn("<svg", svg)
        self.assertIn("C1 · B1", svg)
        self.assertIn("API p50 12.0 ms", svg)

    def test_empty_folder_is_an_explicit_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                load_runs(Path(directory))


if __name__ == "__main__":
    unittest.main()
