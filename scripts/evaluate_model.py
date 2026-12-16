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
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split

from app.brawl_model import (
    DATA_PATH,
    build_pipeline,
    build_random_forest_pipeline,
    read_training_data,
)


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
    random_forest = build_random_forest_pipeline()
    random_forest.fit(train_rows, train_labels)
    forest_labels = random_forest.predict(test_rows)
    forest_positive_class_index = list(random_forest.classes_).index(1)
    forest_positive_probabilities = random_forest.predict_proba(test_rows)[
        :, forest_positive_class_index
    ]
    majority_baseline = DummyClassifier(strategy="most_frequent")
    majority_baseline.fit(train_rows, train_labels)
    majority_labels = majority_baseline.predict(test_rows)
    majority_positive_class_index = list(majority_baseline.classes_).index(1)
    majority_positive_probabilities = majority_baseline.predict_proba(test_rows)[
        :, majority_positive_class_index
    ]
    model_metrics = classification_metrics(
        test_labels,
        [int(label) for label in predicted_labels],
        [float(score) for score in positive_probabilities],
    )
    majority_metrics = classification_metrics(
        test_labels,
        [int(label) for label in majority_labels],
        [float(score) for score in majority_positive_probabilities],
    )
    forest_metrics = classification_metrics(
        test_labels,
        [int(label) for label in forest_labels],
        [float(score) for score in forest_positive_probabilities],
    )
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
        "random_forest": {
            "configuration": {
                "n_estimators": 200,
                "class_weight": "balanced_subsample",
                "random_state": 42,
            },
            "metrics": forest_metrics,
        },
        "random_forest_minus_logistic_regression": {
            metric: forest_metrics[metric] - model_metrics[metric]
            for metric in comparable_metrics
        },
        "majority_baseline": {
            "rule": "Always predict the most frequent result in the training split.",
            "metrics": majority_metrics,
        },
        "model_minus_majority_baseline": {
            metric: model_metrics[metric] - majority_metrics[metric]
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
