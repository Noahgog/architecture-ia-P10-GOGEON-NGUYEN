# Architecture cible

```mermaid
flowchart LR
    C[Client] -->|POST /predict| A[FastAPI]
    A --> V[Validation Pydantic]
    V --> P[One-hot encoding des catégories]
    P --> M[Logistic Regression]
    D[(CSV local)] -.->|entraînement au démarrage| M
    M --> Q[Postprocessing victoire + confiance]
    Q --> J[Réponse JSON]
    B[Benchmark] -.->|PID optionnel : CPU/RSS| A
```

## Baseline Brawl Stars

- modèle : `OneHotEncoder` pour le mode, la carte et les six brawlers, puis
  `LogisticRegression` ;
- service : un processus Uvicorn, endpoint synchrone `/predict` ;
- données : lignes du dataset ranked Hugging Face avec mode, carte, six brawlers
  et résultat du set ;
- protocole : mêmes entrées, mêmes tailles de batch, échauffement exclu et
  répétitions identiques ;
- mesures : médiane, p95, throughput, erreurs et overhead API ;
- charge : exécution séquentielle par défaut, avec un niveau de concurrence
  configurable pour mesurer le throughput sous charge.
- disponibilité : endpoint de vie indépendant du modèle et endpoint de
  readiness vérifiant le chargement des données et du pipeline ;
- cycle de vie : modèle chargé à la première requête ou au contrôle de
  readiness, avec verrou pour éviter plusieurs initialisations concurrentes.
- qualité : `scripts/evaluate_model.py` partage le pipeline d'inférence et
  produit des métriques sur un jeu de test stratifié, sans entraîner sur les
  exemples évalués ; il compare aussi une forêt aléatoire et une baseline
  majoritaire sur les mêmes exemples réservés au test ;
- validation des données : colonnes requises, catégories non vides et labels
  binaires sont vérifiés avant l'entraînement.
- supervision : `/metrics` expose les compteurs de requêtes/erreurs et les
  latences p50/p95/p99 des 1 000 dernières prédictions réussies au maximum ;
  les erreurs de validation HTTP 422 du endpoint `/predict` sont également
  comptées. Les variations temporelles des compteurs permettent de calculer
  débit et taux d'erreur. Le benchmark capture les mêmes percentiles, les
  ressources client, et, avec `--server-pid`, le CPU et le RSS du processus API.

## Préparation des données

```bash
python -m scripts.prepare_brawl_data --limit 20000 \
  --output results/brawlstars_ranked_season56_20k.csv
```

Cette commande télécharge un échantillon du split `season56` à la révision
épinglée par défaut et produit le CSV consommé par le modèle, en conservant
les six choix de brawlers et en déduisant le vainqueur du résultat du set.
Le paramètre `--revision` permet de choisir une autre version immuable du
dataset.

## Évaluation du modèle

L'évaluation hors ligne utilise une séparation stratifiée, paramétrable avec
`--test-size` et `--random-state` via `python -m scripts.evaluate_model`.
Elle rapporte accuracy, balanced accuracy, précision, rappel, F1-score,
ROC-AUC et matrice de confusion. Utiliser un échantillon réel préparé avec
`python -m scripts.prepare_brawl_data` : les scores sur le petit CSV
pédagogique ne sont pas représentatifs.

## Variantes à tester

Comparer la requête unitaire avec des batchs de 4 et 16, puis répéter la mesure
avec `--concurrency 4`. Le throughput est calculé sur le temps réel écoulé du
benchmark, et non sur la somme des latences individuelles. L'évaluation
compare déjà la régression logistique à une forêt aléatoire sur le même split ;
ses résultats ne sont interprétables qu'avec un échantillon réel suffisamment
grand, préparé avec `scripts/prepare_brawl_data.py`.
