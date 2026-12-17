"""Compare les campagnes à 1, 2, 4… workers Uvicorn.

Entrée : un dossier contenant un sous-dossier ``w<N>`` par nombre de
workers, chacun avec le ``summary.csv`` produit par ``scripts.run_campaign``.
Sorties : ``workers_comparison.csv`` (une ligne par workers × concurrence ×
batch, avec le gain par rapport à 1 worker) et, en option, une figure SVG
débit / p95 en batch 1.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path

WORKER_DIR = re.compile(r"^w(\d+)$")
SERIES_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600")
INK, SECONDARY_INK, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"


def load_summaries(input_dir: Path) -> dict[int, list[dict[str, float]]]:
    summaries: dict[int, list[dict[str, float]]] = {}
    for directory in sorted(input_dir.iterdir()):
        match = WORKER_DIR.match(directory.name)
        if match is None or not (directory / "summary.csv").exists():
            continue
        with (directory / "summary.csv").open(newline="", encoding="utf-8") as file:
            summaries[int(match.group(1))] = [
                {key: float(value) for key, value in row.items() if value not in ("", None)}
                for row in csv.DictReader(file)
            ]
    if not summaries:
        raise FileNotFoundError(f"Aucun dossier w<N>/summary.csv dans {input_dir}")
    return dict(sorted(summaries.items()))


def compare(summaries: dict[int, list[dict[str, float]]]) -> list[dict[str, object]]:
    reference_workers = min(summaries)
    reference = {
        (row["concurrency"], row["batch_size"]): row for row in summaries[reference_workers]
    }
    rows = []
    for workers, entries in summaries.items():
        for entry in entries:
            key = (entry["concurrency"], entry["batch_size"])
            base = reference.get(key)
            rows.append(
                {
                    "workers": workers,
                    "concurrency": int(entry["concurrency"]),
                    "batch_size": int(entry["batch_size"]),
                    "throughput_req_s": round(entry["throughput_req_s"], 1),
                    "throughput_req_s_min": round(entry["throughput_req_s_min"], 1),
                    "throughput_req_s_max": round(entry["throughput_req_s_max"], 1),
                    "throughput_instances_s": round(entry["throughput_instances_s"], 1),
                    "throughput_gain_vs_reference": (
                        round(entry["throughput_req_s"] / base["throughput_req_s"], 2)
                        if base
                        else None
                    ),
                    "api_p50_ms": round(entry["api_p50_ms"], 2),
                    "api_p95_ms": round(entry["api_p95_ms"], 2),
                    "framework_overhead_median_ms": round(
                        entry["framework_overhead_median_ms"], 2
                    ),
                    "server_tree_cpu_percent": round(entry["server_cpu_percent"], 1),
                    "server_tree_rss_peak_mb": round(entry["server_memory_peak_rss_mb_max"], 1),
                    "error_rate_max": entry["error_rate_max"],
                }
            )
    rows.sort(key=lambda row: (row["batch_size"], row["concurrency"], row["workers"]))
    return rows


def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def _number(value: float) -> str:
    return f"{value:,.0f}".replace(",", " ") if value >= 100 else f"{value:.1f}".replace(".", ",")


def nice_step(maximum: float, ticks: int = 4) -> float:
    """Pas de graduation « rond » (1, 2, 2,5 ou 5 × 10^k) couvrant ``maximum``."""
    raw = maximum / ticks
    magnitude = 10 ** math.floor(math.log10(raw))
    for factor in (1, 2, 2.5, 5, 10):
        if factor * magnitude >= raw:
            return factor * magnitude
    return 10 * magnitude


def render_svg(rows: list[dict[str, object]], title: str, subtitle: str, batch_size: int = 1) -> str:
    """Deux panneaux à barres groupées (débit, p95) : groupes = concurrence."""
    data = [row for row in rows if row["batch_size"] == batch_size]
    workers = sorted({int(row["workers"]) for row in data})
    concurrencies = sorted({int(row["concurrency"]) for row in data})
    value = {
        (int(row["workers"]), int(row["concurrency"])): row for row in data
    }
    panels = (
        ("throughput_req_s", "Débit (requêtes/s) — plus haut est mieux"),
        ("api_p95_ms", "Latence API p95 (ms) — plus bas est mieux"),
    )
    width, height = 960, 440
    panel_width, top, plot_height, left = 400, 130, 220, 60
    bar, bar_gap, group_gap = 30, 2, 34
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{title}</title>',
        f'<desc id="desc">{subtitle}</desc>',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{width / 2}" y="32" font-family="{FONT}" font-size="19" font-weight="700" text-anchor="middle" fill="{INK}">{title}</text>',
        f'<text x="{width / 2}" y="54" font-family="{FONT}" font-size="13" text-anchor="middle" fill="{SECONDARY_INK}">{subtitle}</text>',
    ]
    legend_x = width / 2 - 100 * len(workers) / 2
    for index, count in enumerate(workers):
        x = legend_x + index * 100
        parts.append(f'<rect x="{x}" y="70" width="12" height="12" rx="2" fill="{SERIES_COLORS[index]}"/>')
        parts.append(
            f'<text x="{x + 18}" y="80" font-family="{FONT}" font-size="13" fill="{INK}">'
            f'{count} worker{"s" if count > 1 else ""}</text>'
        )
    group_width = len(workers) * (bar + bar_gap) - bar_gap
    for panel_index, (field, label) in enumerate(panels):
        origin = left + panel_index * (panel_width + 80)
        step = nice_step(max(float(row[field]) for row in data) * 1.12)
        tick_count = math.ceil(max(float(row[field]) for row in data) * 1.12 / step)
        maximum = step * tick_count
        baseline = top + plot_height
        parts.append(
            f'<text x="{origin}" y="{top - 14}" font-family="{FONT}" font-size="14" font-weight="600" fill="{INK}">{label}</text>'
        )
        for tick in range(1, tick_count + 1):
            y = baseline - plot_height * tick / tick_count
            parts.append(f'<line x1="{origin}" x2="{origin + panel_width}" y1="{y}" y2="{y}" stroke="{GRID}" stroke-width="1"/>')
            parts.append(
                f'<text x="{origin - 8}" y="{y + 4}" font-family="{FONT}" font-size="11" text-anchor="end" fill="{SECONDARY_INK}">{step * tick:g}</text>'
            )
        parts.append(f'<line x1="{origin}" x2="{origin + panel_width}" y1="{baseline}" y2="{baseline}" stroke="{AXIS}" stroke-width="1"/>')
        span = panel_width / len(concurrencies)
        for group_index, concurrency in enumerate(concurrencies):
            group_x = origin + span * group_index + (span - group_width) / 2
            for index, count in enumerate(workers):
                entry = value.get((count, concurrency))
                if entry is None:
                    continue
                amount = float(entry[field])
                bar_height = plot_height * amount / maximum
                x = group_x + index * (bar + bar_gap)
                y = baseline - bar_height
                radius = min(4, bar_height / 2)
                parts.append(
                    f'<path d="M{x},{baseline} V{y + radius} Q{x},{y} {x + radius},{y} '
                    f'H{x + bar - radius} Q{x + bar},{y} {x + bar},{y + radius} V{baseline} Z" '
                    f'fill="{SERIES_COLORS[index]}"><title>{count} worker(s), C{concurrency} : {_number(amount)}</title></path>'
                )
                parts.append(
                    f'<text x="{x + bar / 2}" y="{y - 5}" font-family="{FONT}" font-size="11" text-anchor="middle" fill="{INK}">{_number(amount)}</text>'
                )
            parts.append(
                f'<text x="{group_x + group_width / 2}" y="{baseline + 20}" font-family="{FONT}" font-size="12" text-anchor="middle" fill="{SECONDARY_INK}">C{concurrency}</text>'
            )
        parts.append(
            f'<text x="{origin + panel_width / 2}" y="{baseline + 40}" font-family="{FONT}" font-size="12" text-anchor="middle" fill="{SECONDARY_INK}">Requêtes simultanées côté client</text>'
        )
    parts.append(
        f'<text x="{width / 2}" y="{height - 14}" font-family="{FONT}" font-size="11" text-anchor="middle" fill="{SECONDARY_INK}">'
        f"Médiane de 5 répétitions × 200 requêtes, batch {batch_size} ; détail et [min–max] dans workers_comparison.csv</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Comparer les campagnes multi-workers")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--figure", type=Path)
    parser.add_argument("--title", default="Effet du nombre de workers Uvicorn")
    parser.add_argument("--subtitle", default="Même machine, même séance, artefact identique")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = compare(load_summaries(args.input_dir))
    output = args.input_dir / "workers_comparison.csv"
    write_csv(rows, output)
    print(f"Comparaison écrite dans {output}")
    if args.figure:
        args.figure.write_text(render_svg(rows, args.title, args.subtitle), encoding="utf-8")
        print(f"Figure écrite dans {args.figure}")


if __name__ == "__main__":
    main()
