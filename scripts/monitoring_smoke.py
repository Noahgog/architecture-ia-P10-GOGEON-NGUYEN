from __future__ import annotations

import argparse
import json
from pathlib import Path

import requests


ERROR_RATE_LIMIT = 0.01
ANOMALY_REQUESTS = 5


def run_monitoring_smoke(base_url: str) -> dict[str, object]:
    base_url = base_url.rstrip("/")
    metrics_url = f"{base_url}/metrics"
    prediction_url = f"{base_url}/predict"
    before_response = requests.get(metrics_url, timeout=5.0)
    before_response.raise_for_status()
    before = before_response.json()

    for _ in range(ANOMALY_REQUESTS):
        response = requests.post(
            prediction_url,
            json={"instances": []},
            timeout=5.0,
        )
        if response.status_code != 422:
            raise RuntimeError(
                f"Expected HTTP 422 for the controlled anomaly, "
                f"received {response.status_code}"
            )

    after_response = requests.get(metrics_url, timeout=5.0)
    after_response.raise_for_status()
    after = after_response.json()
    request_delta = (
        after["prediction_requests_total"] - before["prediction_requests_total"]
    )
    error_delta = (
        after["prediction_errors_total"] - before["prediction_errors_total"]
    )
    if request_delta < ANOMALY_REQUESTS or error_delta < ANOMALY_REQUESTS:
        raise RuntimeError(
            "The metrics endpoint did not record every controlled invalid request"
        )

    error_rate = error_delta / request_delta
    alert_triggered = error_rate > ERROR_RATE_LIMIT
    if not alert_triggered:
        raise RuntimeError(
            f"Controlled anomaly did not exceed the {ERROR_RATE_LIMIT:.0%} limit"
        )

    return {
        "scenario": "Five intentionally malformed prediction requests",
        "http_status": 422,
        "request_delta": request_delta,
        "error_delta": error_delta,
        "error_rate": error_rate,
        "error_rate_limit": ERROR_RATE_LIMIT,
        "alert_triggered": alert_triggered,
        "recommended_action": (
            "Investigate the client payload/schema and pause rollout if the "
            "error rate remains above the limit."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Trigger and verify a local API error-rate alert scenario"
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_monitoring_smoke(args.base_url)
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(f"{rendered}\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
