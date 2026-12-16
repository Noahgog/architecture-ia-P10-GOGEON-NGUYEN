from __future__ import annotations

import argparse
import json
import pickle
import platform
import time
from pathlib import Path

import psutil
from sklearn.model_selection import train_test_split

from src.brawl_model import (
    DATA_PATH,
    build_pipeline,
    build_random_forest_pipeline,
    read_training_data,
)
from scripts.benchmark import percentile
from scripts.evaluate_model import classification_metrics
from scripts.process_metrics import PeakRssSampler


MODEL_BUILDERS = {
    "logistic": build_pipeline,
    "random_forest": build_random_forest_pipeline,
}


def compare_model(
    model_name: str,
    data_path: Path = DATA_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
    warmup_repetitions: int = 5,
    timed_repetitions: int = 200,
) -> dict[str, object]:
    if model_name not in MODEL_BUILDERS:
        raise ValueError(f"Unknown model: {model_name}")
    if not 0 < test_size < 1:
        raise ValueError("--test-size doit être strictement compris entre 0 et 1")
    if warmup_repetitions < 0:
        raise ValueError("--warmup-repetitions ne peut pas être négatif")
    if timed_repetitions < 30:
        raise ValueError("--timed-repetitions doit être au moins 30")

    rows, labels = read_training_data(data_path)
    train_rows, test_rows, train_labels, test_labels = train_test_split(
        rows,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )
    model = MODEL_BUILDERS[model_name]()
    model.set_params(classifier__random_state=random_state)
    process = psutil.Process()

    with PeakRssSampler(process) as memory_sampler:
        fit_started = time.perf_counter()
        model.fit(train_rows, train_labels)
        fit_seconds = time.perf_counter() - fit_started

        predicted_labels = [int(label) for label in model.predict(test_rows)]
        positive_class_index = list(model.classes_).index(1)
        positive_scores = [
            float(score)
            for score in model.predict_proba(test_rows)[:, positive_class_index]
        ]
        quality = classification_metrics(
            test_labels,
            predicted_labels,
            positive_scores,
        )

        single_example = [test_rows[0]]
        for _ in range(warmup_repetitions):
            model.predict_proba(single_example)

        latencies_ms = []
        throughput_started = time.perf_counter()
        for _ in range(timed_repetitions):
            started = time.perf_counter()
            model.predict_proba(single_example)
            latencies_ms.append((time.perf_counter() - started) * 1000)
        throughput_seconds = time.perf_counter() - throughput_started
        serialized_model_size = len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))

    return {
        "model": model_name,
        "classifier_configuration": model.named_steps["classifier"].get_params(
            deep=False
        ),
        "encoded_feature_count": int(
            model.named_steps["classifier"].n_features_in_
        ),
        "data_path": str(data_path),
        "random_state": random_state,
        "test_size": test_size,
        "train_samples": len(train_rows),
        "test_samples": len(test_rows),
        "fit_seconds": round(fit_seconds, 4),
        "quality": quality,
        "single_match_inference": {
            "warmup_repetitions": warmup_repetitions,
            "timed_repetitions": timed_repetitions,
            "p50_ms": round(percentile(latencies_ms, 0.50), 4),
            "p95_ms": round(percentile(latencies_ms, 0.95), 4),
            "throughput_predictions_per_second": round(
                timed_repetitions / throughput_seconds,
                2,
            ),
        },
        "serialized_pickle_size_bytes": serialized_model_size,
        "process_peak_rss_mib": round(
            memory_sampler.peak_rss_bytes / (1024 * 1024),
            2,
        ),
        "memory_measurement": (
            "Process RSS sampled every 5 ms from training through serialization; "
            "includes Python, libraries, and loaded dataset."
        ),
        "python": platform.python_version(),
        "platform": platform.platform(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare a model variant on the same stratified test split"
    )
    parser.add_argument("--model", choices=MODEL_BUILDERS, required=True)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--warmup-repetitions", type=int, default=5)
    parser.add_argument("--timed-repetitions", type=int, default=200)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = compare_model(
        model_name=args.model,
        data_path=args.data,
        test_size=args.test_size,
        random_state=args.random_state,
        warmup_repetitions=args.warmup_repetitions,
        timed_repetitions=args.timed_repetitions,
    )
    output = args.output or Path("results") / f"model_comparison_{args.model}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
