"""Lance une campagne de benchmark complète en une commande.

1. démarre l'API (Uvicorn, 1 worker par défaut, ``--workers N`` sinon) avec
   l'artefact versionné ;
2. attend ``/health/ready`` ;
3. exécute ``--repetitions`` fois les concurrences demandées, entrelacées
   (C1 r1, C4 r1, C1 r2, ...) pour que les dérives de la machine touchent
   toutes les configurations de la même manière ;
4. agrège les répétitions (``summary.csv``) et trace la figure ;
5. arrête l'API.

Fonctionne sous Windows, macOS et Linux.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import requests

from scripts.benchmark import power_state


def wait_until_ready(base_url: str, timeout_seconds: float = 60.0) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            if requests.get(f"{base_url}/health/ready", timeout=2.0).ok:
                return
        except requests.RequestException:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"L'API {base_url} n'est pas prête après {timeout_seconds} s")


def stop_process_tree(server: subprocess.Popen) -> None:
    """Arrête le serveur et tous ses descendants.

    Sous Windows, le python.exe d'un venv lance le vrai interpréteur dans un
    processus enfant, et ``--workers`` ajoute des workers : terminer le seul
    lanceur les laisserait tourner.
    """
    try:
        children = psutil.Process(server.pid).children(recursive=True)
    except psutil.NoSuchProcess:
        children = []
    for process in reversed(children):
        try:
            process.terminate()
        except psutil.NoSuchProcess:
            pass
    server.terminate()
    server.wait(timeout=10)
    psutil.wait_procs(children, timeout=10)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Campagne de benchmark complète")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--concurrency", default="1,4")
    parser.add_argument("--batch-sizes", default="1,4,16")
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--figure", type=Path)
    parser.add_argument(
        "--workers",
        type=int,
        help=(
            "Nombre de workers Uvicorn. Si l'option est donnée (même 1), CPU et "
            "RSS du serveur sont additionnés sur tout son arbre de processus."
        ),
    )
    parser.add_argument(
        "--startup-seconds",
        type=float,
        default=3.0,
        help="Attente après /health/ready pour que tous les workers démarrent",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    power = power_state()
    if power["on_battery"]:
        print(
            "ATTENTION : machine sur batterie "
            f"({power['battery_percent']} %). "
            "Les fréquences CPU peuvent être bridées ; brancher le secteur pour "
            "une campagne de référence.",
            file=sys.stderr,
        )

    base_url = f"http://127.0.0.1:{args.port}"
    environment = {key: value for key, value in os.environ.items() if key != "BRAWL_DATA_PATH"}
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
            "--log-level",
            "warning",
            *(["--workers", str(args.workers)] if args.workers is not None else []),
        ],
        env=environment,
    )
    try:
        wait_until_ready(base_url)
        if args.workers is not None:
            if args.workers < 1:
                raise ValueError("--workers doit valoir au moins 1")
            # /health/ready répond dès le premier worker prêt : on laisse
            # les autres démarrer avant de figer l'arbre de processus mesuré.
            time.sleep(args.startup_seconds)
            for _ in range(20):
                requests.get(f"{base_url}/health/ready", timeout=5.0)
            tree_option = ["--server-tree-pid", str(server.pid)]
        else:
            tree_option = []
        for repetition in range(1, args.repetitions + 1):
            for concurrency in args.concurrency.split(","):
                label = f"api_c{concurrency}_r{repetition}"
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "scripts.benchmark",
                        "--url",
                        f"{base_url}/predict",
                        "--requests",
                        str(args.requests),
                        "--batch-sizes",
                        args.batch_sizes,
                        "--concurrency",
                        concurrency,
                        "--output-dir",
                        str(args.output_dir),
                        "--label",
                        label,
                        *tree_option,
                    ],
                    env=environment,
                    check=True,
                )
    finally:
        stop_process_tree(server)

    summarize = [
        sys.executable,
        "-m",
        "scripts.summarize_benchmarks",
        "--input-dir",
        str(args.output_dir),
    ]
    if args.figure:
        summarize += ["--figure", str(args.figure)]
    subprocess.run(summarize, check=True)


if __name__ == "__main__":
    main()
