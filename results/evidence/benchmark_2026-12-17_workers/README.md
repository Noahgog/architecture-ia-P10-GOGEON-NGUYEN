# Variante multi-workers — 17/12/2026, Intel Windows sur secteur

Commandes exécutées depuis la racine du dépôt, l'une après l'autre dans la
même séance :

```bash
for w in 1 2 4; do
  python -m scripts.run_campaign --output-dir results/evidence/benchmark_2026-12-17_workers/w$w \
    --workers $w --concurrency 1,4,8 --batch-sizes 1,16
done
python -m scripts.compare_workers --input-dir results/evidence/benchmark_2026-12-17_workers \
  --figure docs/benchmark_workers.svg
```

| Élément | Valeur |
|---|---|
| Machine | Intel Core Ultra 7 155H (6 P + 8 E + 2 LP-E cœurs, 22 threads), 15,4 GiB, Windows 11 (build 26300) |
| Alimentation | secteur ; performance CPU relevée avant chaque exécution : 111 à 232 % de la fréquence de base |
| Modèle | `artifacts/model.joblib`, SHA-256 `502804cd…`, identique serveur et benchmark |
| Plan | 1, 2, 4 workers × concurrence 1, 4, 8 × batch 1, 16 ; 5 échauffements + 200 requêtes ; 5 répétitions entrelacées par configuration |
| CPU et RSS serveur | additionnés sur tout l'arbre de processus (`--server-tree-pid`) : lanceur du venv, superviseur Uvicorn et workers |
| Code | commit `a4e03d7` plus les ajouts `--workers` et `--server-tree-pid` de `run_campaign.py`, `benchmark.py` et `process_metrics.py`, commités juste après. Le code de l'API servie est celui de `a4e03d7`. |

Les nombres de workers n'ont pas pu être entrelacés, car chaque
configuration redémarre le serveur. Les plages [min–max] entre répétitions
sont larges sur ce portable : comparer les configurations entre elles dans
cette séance, pas avec une autre séance (1 worker y sert 180 req/s à C4/B1,
contre 258 req/s lors de la campagne du matin).

## Fichiers

- `w<N>/` : mesures brutes et `summary.csv` pour N workers ;
- `workers_comparison.csv` : une ligne par workers × concurrence × batch,
  avec le gain de débit par rapport à 1 worker.
