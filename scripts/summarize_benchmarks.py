"""Agrège les répétitions d'une campagne de benchmark en tableau et figure.

Entrée : les CSV ``api_c<C>_r<R>.csv`` produits par ``scripts.benchmark``.
Sorties : ``summary.csv`` (médiane des répétitions, min et max) et une figure
SVG de décomposition de la latence API (modèle / framework / transport).
"""

from __future__ import annotations

import argparse
import csv
import re
import statistics
from collections import defaultdict
from pathlib import Path

RUN_PATTERN = re.compile(r"api_c(\d+)_r(\d+)\.csv$")

MEDIAN_FIELDS = (
    "model_p50_ms",
    "server_model_median_ms",
    "framework_overhead_median_ms",
    "transport_overhead_median_ms",
    "service_overhead_median_ms",
    "service_overhead_share_pct",
    "api_p50_ms",
    "api_p95_ms",
    "api_p99_ms",
    "throughput_req_s",
    "throughput_instances_s",
    "server_cpu_percent",
)
RANGE_FIELDS = ("api_p50_ms", "api_p95_ms", "throughput_req_s")


def load_runs(input_dir: Path) -> dict[tuple[int, int], list[dict[str, float]]]:
    runs: dict[tuple[int, int], list[dict[str, float]]] = defaultdict(list)
    for path in sorted(input_dir.glob("api_c*_r*.csv")):
        if RUN_PATTERN.search(path.name) is None:
            continue
        with path.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                values = {
                    key: float(value)
                    for key, value in row.items()
                    if value not in ("", None)
                }
                runs[(int(values["concurrency"]), int(values["batch_size"]))].append(
                    values
                )
    if not runs:
        raise FileNotFoundError(f"Aucun fichier api_c*_r*.csv dans {input_dir}")
    return runs


def summarize_runs(
    runs: dict[tuple[int, int], list[dict[str, float]]],
) -> list[dict[str, object]]:
    summary = []
    for (concurrency, batch_size), rows in sorted(runs.items()):
        entry: dict[str, object] = {
            "concurrency": concurrency,
            "batch_size": batch_size,
            "repetitions": len(rows),
            "requests_per_repetition": int(rows[0]["requests"]),
        }
        for field in MEDIAN_FIELDS:
            values = [row[field] for row in rows if field in row]
            entry[field] = round(statistics.median(values), 4) if values else None
        for field in RANGE_FIELDS:
            values = [row[field] for row in rows]
            entry[f"{field}_min"] = round(min(values), 4)
            entry[f"{field}_max"] = round(max(values), 4)
        entry["error_rate_max"] = max(row["error_rate"] for row in rows)
        peaks = [
            row["server_memory_peak_rss_mb"]
            for row in rows
            if "server_memory_peak_rss_mb" in row
        ]
        entry["server_memory_peak_rss_mb_max"] = round(max(peaks), 2) if peaks else None
        summary.append(entry)
    return summary


def write_csv(summary: list[dict[str, object]], output: Path) -> None:
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)


def render_svg(
    summary: list[dict[str, object]],
    title: str,
    subtitle: str = (
        "Segments : médianes par requête (ms), médiane des répétitions — "
        "C = concurrence, B = batch"
    ),
) -> str:
    """Barres empilées : inférence, overhead framework, overhead transport."""
    segments = (
        ("server_model_median_ms", "Inférence (modèle)", "#4f7cff"),
        ("framework_overhead_median_ms", "Framework (validation, thread pool, JSON)", "#f5a623"),
        ("transport_overhead_median_ms", "Transport + client HTTP", "#d0567c"),
    )
    width, left, right = 960, 110, 230
    bar_height, gap, top = 30, 16, 110
    height = top + len(summary) * (bar_height + gap) + 70
    total_max = max(
        sum(float(entry[key] or 0) for key, _, _ in segments) for entry in summary
    )
    scale = (width - left - right) / (total_max * 1.08)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'role="img" aria-labelledby="title">',
        f'<title id="title">{title}</title>',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{width / 2}" y="32" font-family="system-ui, sans-serif" '
        f'font-size="19" font-weight="700" text-anchor="middle" fill="#1f2937">{title}</text>',
        f'<text x="{width / 2}" y="54" font-family="system-ui, sans-serif" '
        f'font-size="13" text-anchor="middle" fill="#4b5563">{subtitle}</text>',
    ]
    legend_x = left
    for _, label, color in segments:
        parts.append(
            f'<rect x="{legend_x}" y="72" width="14" height="14" fill="{color}"/>'
            f'<text x="{legend_x + 20}" y="84" font-family="system-ui, sans-serif" '
            f'font-size="12" fill="#1f2937">{label}</text>'
        )
        legend_x += 26 + len(label) * 6.6

    for index, entry in enumerate(summary):
        y = top + index * (bar_height + gap)
        parts.append(
            f'<text x="{left - 10}" y="{y + bar_height / 2 + 5}" '
            f'font-family="system-ui, sans-serif" font-size="13" text-anchor="end" '
            f'fill="#1f2937">C{entry["concurrency"]} · B{entry["batch_size"]}</text>'
        )
        x = float(left)
        total = 0.0
        for key, _, color in segments:
            value = float(entry[key] or 0)
            total += value
            segment_width = value * scale
            parts.append(
                f'<rect x="{x:.1f}" y="{y}" width="{segment_width:.1f}" '
                f'height="{bar_height}" fill="{color}"/>'
            )
            if segment_width > 34:
                parts.append(
                    f'<text x="{x + segment_width / 2:.1f}" y="{y + bar_height / 2 + 4}" '
                    f'font-family="system-ui, sans-serif" font-size="11" '
                    f'text-anchor="middle" fill="#ffffff">{value:.1f}</text>'
                )
            x += segment_width
        share = entry["service_overhead_share_pct"]
        parts.append(
            f'<text x="{x + 8:.1f}" y="{y + bar_height / 2 + 5}" '
            f'font-family="system-ui, sans-serif" font-size="12" fill="#1f2937">'
            f'API p50 {float(entry["api_p50_ms"]):.1f} ms · overhead {share:.0f} %</text>'
        )
    parts.append(
        f'<text x="{left}" y="{height - 24}" font-family="system-ui, sans-serif" '
        f'font-size="11" fill="#6b7280">Source : results/evidence — décomposition '
        f'par requête via l’en-tête x-server-time-ms et model_latency_ms.</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Agrège une campagne de benchmark")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--figure", type=Path)
    parser.add_argument(
        "--title", default="Où passe le temps d’une requête /predict ?"
    )
    parser.add_argument("--subtitle")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = summarize_runs(load_runs(args.input_dir))
    output = args.input_dir / "summary.csv"
    write_csv(summary, output)
    print(f"Synthèse écrite dans {output}")
    if args.figure:
        args.figure.parent.mkdir(parents=True, exist_ok=True)
        svg = (
            render_svg(summary, args.title, args.subtitle)
            if args.subtitle
            else render_svg(summary, args.title)
        )
        args.figure.write_text(svg, encoding="utf-8")
        print(f"Figure écrite dans {args.figure}")


if __name__ == "__main__":
    main()
