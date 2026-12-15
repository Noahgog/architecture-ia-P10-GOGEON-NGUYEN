from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from app.brawl_model import DATA_PATH, build_pipeline, read_training_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Évalue le modèle Brawl Stars sur un jeu de test stratifié"
    )
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        help="Chemin JSON facultatif pour enregistrer les résultats",
    )
    return parser.parse_args()


def classification_metrics(
    labels: list[int],
    predicted_labels: list[int],
    ranking_scores: list[float],
) -> dict[str, Any]:
    return {
        "accuracy": float(accuracy_score(labels, predicted_labels)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted_labels)),
        "precision": float(precision_score(labels, predicted_labels, zero_division=0)),
        "recall": float(recall_score(labels, predicted_labels, zero_division=0)),
        "f1": float(f1_score(labels, predicted_labels, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, ranking_scores)),
        "confusion_matrix": confusion_matrix(
            labels, predicted_labels, labels=[0, 1]
        ).tolist(),
    }


def evaluate_model(
    data_path: Path = DATA_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    if not 0 < test_size < 1:
        raise ValueError("--test-size doit être strictement compris entre 0 et 1")

    rows, labels = read_training_data(data_path)
    class_counts = {label: labels.count(label) for label in (0, 1)}
    if min(class_counts.values()) < 2:
        raise ValueError("Chaque classe doit contenir au moins deux exemples")

    test_count = math.ceil(len(labels) * test_size)
    if test_count < 2 or len(labels) - test_count < 2:
        raise ValueError(
            "Les jeux d'entraînement et de test doivent avoir au moins 2 lignes"
        )

    train_rows, test_rows, train_labels, test_labels = train_test_split(
        rows,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )
    model = build_pipeline()
    model.fit(train_rows, train_labels)

    predicted_labels = model.predict(test_rows)
    positive_class_index = list(model.classes_).index(1)
    positive_probabilities = model.predict_proba(test_rows)[:, positive_class_index]
    elo_differences = [float(row[2]) - float(row[3]) for row in test_rows]
    elo_predictions = [int(difference > 0) for difference in elo_differences]
    model_metrics = classification_metrics(
        test_labels,
        [int(label) for label in predicted_labels],
        [float(score) for score in positive_probabilities],
    )
    elo_metrics = classification_metrics(test_labels, elo_predictions, elo_differences)
    comparable_metrics = (
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
    )
    return {
        "data_path": str(data_path),
        "random_state": random_state,
        "test_size": test_size,
        "train_samples": len(train_rows),
        "test_samples": len(test_rows),
        "class_counts": {str(label): count for label, count in class_counts.items()},
        "metrics": model_metrics,
        "elo_baseline": {
            "rule": (
                "Predict team 1 when its average Elo is strictly higher; "
                "ties predict team 2."
            ),
            "metrics": elo_metrics,
        },
        "model_minus_elo_baseline": {
            metric: model_metrics[metric] - elo_metrics[metric]
            for metric in comparable_metrics
        },
    }


def main() -> None:
    args = parse_args()
    results = evaluate_model(args.data, args.test_size, args.random_state)
    rendered = json.dumps(results, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(f"{rendered}\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
