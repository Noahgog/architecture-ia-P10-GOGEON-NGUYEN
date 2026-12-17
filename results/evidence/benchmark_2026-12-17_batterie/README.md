# Campagne API du 17/12/2026 — sur batterie (comparaison)

La campagne de référence est [`../benchmark_2026-12-17_secteur/`](../benchmark_2026-12-17_secteur/),
réalisée sur la même machine branchée au secteur. Celle-ci est conservée pour
mesurer l'effet de l'alimentation.

Commande exécutée depuis la racine du dépôt :

```bash
python -m scripts.run_campaign --output-dir results/evidence/benchmark_2026-12-17 \
  --figure docs/benchmark_overhead.svg
# dossier renommé ensuite en benchmark_2026-12-17_batterie
```

| Élément | Valeur |
|---|---|
| Machine | Intel Core Ultra 7 155H, 16 cœurs / 22 threads, 15,4 GiB, Windows 11 (build 26300) |
| Alimentation | **batterie (63 %)**, plan d'alimentation « Équilibré ». Le champ `cpu_freq_current_mhz` (1 400) des JSON est la fréquence de base renvoyée par psutil sous Windows, pas la fréquence réelle, qui n'a pas été mesurée pour cette campagne. |
| Logiciel | Python 3.11.8, FastAPI 0.115.6, Uvicorn 0.34.0, scikit-learn 1.6.1, joblib 1.4.2 |
| Modèle servi | `artifacts/model.joblib`, SHA-256 `502804cd…`, 15 890 lignes d'entraînement, 678 caractéristiques |
| Plan | batch 1, 4, 16 × concurrence 1, 4 ; 5 échauffements + 200 requêtes ; 5 répétitions entrelacées |
| Client | `requests.post`, nouvelle connexion TCP par requête, loopback |

## Fichiers

- `api_c<C>_r<R>.csv` : une ligne par batch, agrégats de la répétition R à la
  concurrence C ;
- `api_c<C>_r<R>_raw.csv` : une ligne par requête (`api_ms`, `server_ms`,
  `server_model_ms`, latence du modèle seul, instant de départ, échec) ;
- `api_c<C>_r<R>.json` : métadonnées (machine, alimentation, versions,
  provenance des modèles servi et local, PID serveur) ;
- `summary.csv` : médiane des 5 répétitions et [min, max], produit par
  `scripts/summarize_benchmarks.py`.

## Note sur le champ `git_commit`

Les JSON citent le commit `1b27e71`. Ce commit local a été réécrit avant
publication pour retirer un chemin absolu de la machine dans le champ
`artifact_path` de `artifacts/model_metadata.json`. Il est devenu
`8aa09f1`. La seule différence de code entre les deux est ce champ dans
`scripts/train_model.py`, qui n'est pas exécuté pendant la campagne :
`scripts/benchmark.py`, `scripts/run_campaign.py`, `app/` et `src/` sont
identiques.
