from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import itertools
import json
from collections import Counter
from pathlib import Path

from datasets import load_dataset


OUTPUT_COLUMNS = [
    "mode",
    "map",
    *(f"team_{team}_brawler_{slot}" for team in (1, 2) for slot in (1, 2, 3)),
    "team_1_win",
]
DEFAULT_DATASET_REVISION = "413456f142b8e9a14d96da65ab9e51a0e25ea922"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prépare un échantillon du dataset Brawl Stars ranked"
    )
    parser.add_argument("--limit", type=int, default=100_000)
    parser.add_argument("--output", default="results/brawlstars_ranked_prepared.csv")
    parser.add_argument("--season", default="season56")
    parser.add_argument("--revision", default=DEFAULT_DATASET_REVISION)
    parser.add_argument(
        "--shuffle-buffer-size",
        type=int,
        default=0,
        help="Mélange déterministe du flux avec un tampon de cette taille; 0 désactive",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--metadata-output",
        type=Path,
        help="Chemin facultatif pour enregistrer la provenance et le hash du CSV",
    )
    return parser.parse_args()


def team_1_won(record: object) -> int | None:
    outcomes = str(record).split("-")
    if not outcomes or any(outcome not in {"T1", "T2"} for outcome in outcomes):
        return None

    team_1_wins = outcomes.count("T1")
    team_2_wins = outcomes.count("T2")
    if team_1_wins == team_2_wins:
        return None
    return int(team_1_wins > team_2_wins)


def prepare_row(source: dict[str, object]) -> dict[str, object] | None:
    label = team_1_won(source.get("record"))
    if label is None:
        return None

    row: dict[str, object] = {
        "mode": source["mode"],
        "map": source["map"],
        "team_1_win": label,
    }
    for team in (1, 2):
        for slot in range(3):
            name = str(source[f"t{team}_b{slot}_name"]).strip()
            if not name:
                return None
            row[f"team_{team}_brawler_{slot + 1}"] = name
    return row


def main() -> None:
    args = parse_args()
    if args.limit < 1:
        raise ValueError("--limit doit être positif")
    if args.shuffle_buffer_size < 0:
        raise ValueError("--shuffle-buffer-size ne peut pas être négatif")

    dataset = load_dataset(
        "EliF77/brawlstars-ranked",
        args.season,
        split="train",
        streaming=True,
        revision=args.revision,
    )
    if args.shuffle_buffer_size:
        dataset = dataset.shuffle(
            seed=args.seed,
            buffer_size=args.shuffle_buffer_size,
        )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    source_rows = 0
    for source in itertools.islice(dataset, args.limit):
        source_rows += 1
        row = prepare_row(source)
        if row is not None:
            rows.append(row)

    if len({row["team_1_win"] for row in rows}) < 2:
        raise ValueError("L'échantillon préparé ne contient pas les deux classes")

    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} lignes écrites dans {output}")

    if args.metadata_output is not None:
        metadata = {
            "dataset": "EliF77/brawlstars-ranked",
            "configuration": args.season,
            "revision": args.revision,
            "streaming": True,
            "sample_limit": args.limit,
            "shuffle_buffer_size": args.shuffle_buffer_size,
            "seed": args.seed,
            "source_rows_read": source_rows,
            "valid_rows_written": len(rows),
            "invalid_rows_skipped": source_rows - len(rows),
            "label_counts": dict(
                sorted(Counter(str(row["team_1_win"]) for row in rows).items())
            ),
            "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "datasets_version": importlib.metadata.version("datasets"),
        }
        args.metadata_output.parent.mkdir(parents=True, exist_ok=True)
        args.metadata_output.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
