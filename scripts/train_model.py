"""Entraîne le modèle déployé et l'enregistre comme artefact joblib.

L'artefact est entraîné sur la partie entraînement du même split stratifié
que ``scripts.evaluate_model`` : le modèle servi par l'API est donc exactement
celui dont la qualité est mesurée sur le holdout, sans fuite de données.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
from sklearn.model_selection import train_test_split

from scripts.evaluate_model import classification_metrics
from src.brawl_model import (
    DATA_PATH,
    MODEL_PATH,
    build_pipeline,
    display_path,
    file_sha256,
    metadata_path_for,
    model_config,
    read_training_data,
)


def train_artifact(
    data_path: Path = DATA_PATH,
    model_path: Path = MODEL_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, object]:
    if not 0 < test_size < 1:
        raise ValueError("--test-size doit être strictement compris entre 0 et 1")

    rows, labels = read_training_data(data_path)
    train_rows, test_rows, train_labels, test_labels = train_test_split(
        rows,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )
    model = build_pipeline()
    fit_started = time.perf_counter()
    model.fit(train_rows, train_labels)
    fit_seconds = time.perf_counter() - fit_started

    positive_class_index = list(model.classes_).index(1)
    quality = classification_metrics(
        test_labels,
        [int(label) for label in model.predict(test_rows)],
        [float(score) for score in model.predict_proba(test_rows)[:, positive_class_index]],
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    metadata: dict[str, object] = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": "logistic",
        "classifier_configuration": model_config()["baseline"],
        "format": "joblib (pickle) — scikit-learn Pipeline OneHotEncoder + LogisticRegression",
        "numeric_precision": "float64",
        "data_path": display_path(data_path),
        "data_sha256": file_sha256(data_path),
        "data_rows": len(rows),
        "test_size": test_size,
        "random_state": random_state,
        "train_samples": len(train_rows),
        "test_samples": len(test_rows),
        "fit_seconds": round(fit_seconds, 4),
        "encoded_feature_count": int(model.named_steps["classifier"].n_features_in_),
        "holdout_quality": quality,
        "artifact_path": display_path(model_path),
        "artifact_size_bytes": model_path.stat().st_size,
        "artifact_sha256": file_sha256(model_path),
        "python": platform.python_version(),
        "package_versions": {
            package: importlib.metadata.version(package)
            for package in ("scikit-learn", "joblib", "numpy", "scipy")
        },
    }
    metadata_path_for(model_path).write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Entraîne le modèle déployé et écrit l'artefact joblib"
    )
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output", type=Path, default=MODEL_PATH)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = train_artifact(args.data, args.output, args.test_size, args.random_state)
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
