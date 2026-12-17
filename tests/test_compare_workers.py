from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from scripts.compare_workers import compare, load_summaries, render_svg

FIELDS = (
    "concurrency", "batch_size", "throughput_req_s", "throughput_req_s_min",
    "throughput_req_s_max", "throughput_instances_s", "api_p50_ms", "api_p95_ms",
    "framework_overhead_median_ms", "server_cpu_percent",
    "server_memory_peak_rss_mb_max", "error_rate_max",
)


def _write(directory: Path, workers: int, throughput: float) -> None:
    folder = directory / f"w{workers}"
    folder.mkdir()
    with (folder / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        for concurrency in (1, 4):
            writer.writerow(
                {
                    "concurrency": concurrency, "batch_size": 1,
                    "throughput_req_s": throughput * concurrency,
                    "throughput_req_s_min": throughput, "throughput_req_s_max": throughput * 5,
                    "throughput_instances_s": throughput * concurrency,
                    "api_p50_ms": 10.0, "api_p95_ms": 30.0,
                    "framework_overhead_median_ms": 1.0, "server_cpu_percent": 50.0 * workers,
                    "server_memory_peak_rss_mb_max": 180.0 * workers, "error_rate_max": 0.0,
                }
            )


class CompareWorkersTests(unittest.TestCase):
    def test_gain_is_relative_to_the_smallest_worker_count(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            _write(directory, 1, 100.0)
            _write(directory, 4, 250.0)
            (directory / "notes").mkdir()

            rows = compare(load_summaries(directory))

        gains = {(row["workers"], row["concurrency"]): row["throughput_gain_vs_reference"] for row in rows}
        self.assertEqual(gains[(1, 4)], 1.0)
        self.assertEqual(gains[(4, 4)], 2.5)
        self.assertEqual(rows[-1]["server_tree_rss_peak_mb"], 720.0)

    def test_missing_worker_directories_fail_explicitly(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            with self.assertRaises(FileNotFoundError):
                load_summaries(Path(name))

    def test_figure_has_one_bar_per_worker_and_concurrency_and_panel(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            _write(directory, 1, 100.0)
            _write(directory, 2, 150.0)
            svg = render_svg(compare(load_summaries(directory)), "Titre", "Sous-titre")

        self.assertTrue(svg.startswith("<svg"))
        self.assertEqual(svg.count("<path "), 2 * 2 * 2)
        self.assertIn("2 workers", svg)


if __name__ == "__main__":
    unittest.main()
