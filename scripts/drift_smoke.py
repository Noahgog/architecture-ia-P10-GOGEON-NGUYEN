"""Scénario de dérive simulée : des catégories inconnues du modèle.

Le ``OneHotEncoder`` est configuré avec ``handle_unknown="ignore"`` : une
carte ou un brawler absent de l'entraînement est ignoré en silence, et l'API
continue de répondre HTTP 200 avec une prédiction dégradée. Aucune erreur ne
signale donc ce type de dérive ; seul l'indicateur ``unknown_category_rate``
de ``/metrics`` le rend visible.

Le scénario envoie deux phases de trafic à une API déjà démarrée :

1. **nominale** : des matchs tirés du jeu de test réel (split stratifié
   identique à l'entraînement), donc représentatifs du trafic attendu ;
2. **dérive simulée** : les mêmes matchs, dont une part reçoit un brawler
   « de la saison suivante » ou une carte nouvelle, inventés pour le test.

Pour chaque phase, il calcule le taux de valeurs catégorielles inconnues à
partir des compteurs de ``/metrics`` et vérifie que l'alerte reste muette en
phase nominale et se déclenche en phase de dérive.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import requests
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split

from src.brawl_model import BrawlMatch, predict_batch, read_training_data

UNKNOWN_RATE_LIMIT = 0.02
NEW_BRAWLERS = ("brawler-saison57-a", "brawler-saison57-b", "brawler-saison57-c")
NEW_MAP = "Carte inédite saison 57"


def holdout_matches(
    data_path: Path, random_state: int = 42
) -> list[tuple[dict[str, object], int]]:
    """Matchs du jeu de test et leur label, avec le même split que l'entraînement."""
    features, labels = read_training_data(data_path)
    _, test_features, _, test_labels = train_test_split(
        features,
        labels,
        test_size=0.2,
        random_state=random_state,
        stratify=labels,
    )
    return [
        (
            {
                "mode": row[0],
                "map": row[1],
                "team_1_brawlers": list(row[2:5]),
                "team_2_brawlers": list(row[5:8]),
            },
            label,
        )
        for row, label in zip(test_features, test_labels)
    ]


def local_balanced_accuracy(matches: list[dict[str, object]], labels: list[int]) -> float:
    """Balanced accuracy de l'artefact local sur des matchs labellisés."""
    predictions, _ = predict_batch(
        [
            BrawlMatch(
                mode=str(match["mode"]),
                map=str(match["map"]),
                team_1_brawlers=tuple(match["team_1_brawlers"]),  # type: ignore[arg-type]
                team_2_brawlers=tuple(match["team_2_brawlers"]),  # type: ignore[arg-type]
            )
            for match in matches
        ]
    )
    return float(balanced_accuracy_score(labels, [item.label for item in predictions]))


def drift(
    matches: list[dict[str, object]],
    brawler_share: float,
    map_share: float,
    seed: int,
) -> list[dict[str, object]]:
    """Copie des matchs où une part reçoit un brawler ou une carte inconnus."""
    generator = random.Random(seed)
    drifted = []
    for match in matches:
        changed = {
            **match,
            "team_1_brawlers": list(match["team_1_brawlers"]),  # type: ignore[arg-type]
        }
        if generator.random() < brawler_share:
            changed["team_1_brawlers"][generator.randrange(3)] = generator.choice(NEW_BRAWLERS)
        if generator.random() < map_share:
            changed["map"] = NEW_MAP
        drifted.append(changed)
    return drifted


def _metrics(base_url: str) -> dict[str, float]:
    response = requests.get(f"{base_url}/metrics", timeout=5.0)
    response.raise_for_status()
    return response.json()


def send_phase(
    base_url: str,
    matches: list[dict[str, object]],
    batch_size: int,
) -> dict[str, object]:
    before = _metrics(base_url)
    statuses: dict[int, int] = {}
    for start in range(0, len(matches), batch_size):
        response = requests.post(
            f"{base_url}/predict",
            json={"instances": matches[start : start + batch_size]},
            timeout=10.0,
        )
        statuses[response.status_code] = statuses.get(response.status_code, 0) + 1
    after = _metrics(base_url)

    values = after["categorical_values_total"] - before["categorical_values_total"]
    unknown = after["unknown_categories_total"] - before["unknown_categories_total"]
    affected = (
        after["instances_with_unknown_total"] - before["instances_with_unknown_total"]
    )
    rate = unknown / values if values else 0.0
    return {
        "instances": len(matches),
        "http_status_counts": {str(code): count for code, count in sorted(statuses.items())},
        "categorical_values": values,
        "unknown_categories": unknown,
        "instances_with_unknown": affected,
        "instances_with_unknown_share": affected / len(matches) if matches else 0.0,
        "unknown_category_rate": rate,
        "alert_triggered": rate > UNKNOWN_RATE_LIMIT,
    }


def run_drift_smoke(
    base_url: str,
    data_path: Path,
    instances: int = 500,
    batch_size: int = 10,
    brawler_share: float = 0.20,
    map_share: float = 0.10,
    seed: int = 42,
) -> dict[str, object]:
    base_url = base_url.rstrip("/")
    pool = holdout_matches(data_path)
    sample = random.Random(seed).sample(pool, min(instances, len(pool)))
    nominal = [match for match, _ in sample]
    labels = [label for _, label in sample]
    drifted = drift(nominal, brawler_share, map_share, seed)

    nominal_result = send_phase(base_url, nominal, batch_size)
    drift_result = send_phase(base_url, drifted, batch_size)

    if nominal_result["alert_triggered"]:
        raise RuntimeError("L'alerte de dérive s'est déclenchée sur le trafic nominal")
    if not drift_result["alert_triggered"]:
        raise RuntimeError("L'alerte de dérive ne s'est pas déclenchée sur la dérive simulée")

    return {
        "scenario": (
            "Dérive simulée de type « nouvelle saison » : brawlers et carte "
            "absents de l'entraînement, ignorés en silence par le one-hot"
        ),
        "type": "simulé",
        "data": "matchs du jeu de test (split stratifié 80/20, random_state 42)",
        "batch_size": batch_size,
        "drift_parameters": {
            "brawler_share": brawler_share,
            "map_share": map_share,
            "new_brawlers": list(NEW_BRAWLERS),
            "new_map": NEW_MAP,
            "seed": seed,
        },
        "unknown_category_rate_limit": UNKNOWN_RATE_LIMIT,
        "nominal": nominal_result,
        "drift": drift_result,
        "quality_impact": {
            "description": (
                "Balanced accuracy de l'artefact local sur les mêmes matchs "
                "labellisés, avant et après la dérive simulée"
            ),
            "nominal_balanced_accuracy": local_balanced_accuracy(nominal, labels),
            "drift_balanced_accuracy": local_balanced_accuracy(drifted, labels),
        },
        "observation": (
            "Pendant la dérive, l'API répond toujours HTTP 200 : ni le taux "
            "d'erreur ni la latence ne la révèlent ; seul le taux de "
            "catégories inconnues la détecte."
        ),
        "recommended_action": (
            "Identifier les catégories inconnues dans le journal des requêtes, "
            "collecter des matchs récents labellisés, réentraîner l'artefact "
            "(scripts.train_model) et vérifier sa balanced accuracy avant de "
            "le déployer ; en attendant, signaler aux clients que les "
            "prédictions concernées sont moins fiables."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scénario de dérive simulée sur une API locale")
    parser.add_argument("--base-url", default="http://127.0.0.1:8001")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("results/brawlstars_ranked_season56_20k.csv"),
    )
    parser.add_argument("--instances", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_drift_smoke(args.base_url, args.data, args.instances, args.batch_size)
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(f"{rendered}\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
