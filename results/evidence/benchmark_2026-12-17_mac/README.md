# Campagne API Apple M5 — 17/12/2026

Campagne complémentaire au benchmark Intel Windows sur secteur. Le script a
détecté que l'Apple M5 était **sur batterie** (98 % au premier relevé) et a
émis son avertissement; ces résultats ne sont donc pas une référence Mac sur
secteur. Ne pas attribuer directement les écarts au seul système
d'exploitation ou au processeur, puisque le matériel et l'alimentation
diffèrent.

| Élément | Valeur |
|---|---|
| Machine | Apple M5, 10 CPU logiques, 16 GiB |
| Système / Python | macOS 27.3, Python 3.9.6 |
| Alimentation | Batterie, 98 % au premier relevé |
| Modèle | Artefact vérifié, 15 890 lignes d'entraînement, 678 caractéristiques |
| Jeu source | SHA-256 `5c6b0fd078b1d13250eda1d6ccd763c504dcc97255903b7efc29b91176073291` |
| Artefact | SHA-256 `502804cdedf7d3b3ac846bbc8100c77083f7908ba55c1ad26a0c09a77ac94e5c` |
| Plan | Batch 1, 4, 16 × concurrence 1, 4; 5 répétitions × 200 requêtes |
| Exécution | Commit `ac4caf9067eb18c1e7c00f6c91636747daaaadf6` |

Commande exécutée :

```bash
python -m scripts.run_campaign \
  --output-dir results/evidence/benchmark_2026-12-17_mac \
  --figure docs/benchmark_overhead_mac.svg
```

Le `summary.csv` contient les médianes et plages sur cinq répétitions; chaque
`*_raw.csv` conserve les observations par requête. La part de requêtes où
`api_ms - server_ms > 15 ms` est nulle dans cette campagne (0 sur 3 000 pour
chaque niveau de concurrence, tous batches confondus). Une nouvelle campagne
sur secteur est nécessaire pour compléter la comparaison.
