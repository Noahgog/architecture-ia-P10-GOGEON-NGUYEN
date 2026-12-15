# Architecture cible

```mermaid
flowchart LR
    C[Client] -->|POST /predict| A[FastAPI]
    A --> V[Validation Pydantic]
    V --> P[Preprocessing catégories + numériques]
    P --> M[Logistic Regression]
    M --> Q[Postprocessing victoire + confiance]
    Q --> J[Réponse JSON]
```

## Baseline Brawl Stars

- modèle : `ColumnTransformer` avec `OneHotEncoder` pour le mode et la carte,
  `StandardScaler` pour les agrégats numériques, puis `LogisticRegression` ;
- service : un processus Uvicorn, endpoint synchrone `/predict` ;
- données : lignes du dataset ranked Hugging Face, agrégées par équipe
  (Elo et niveau de pouvoir moyens) ;
- protocole : mêmes entrées, mêmes tailles de batch, répétitions identiques ;
- mesures : médiane, p95, throughput, erreurs et overhead API ;
- charge : exécution séquentielle par défaut, avec un niveau de concurrence
  configurable pour mesurer le throughput sous charge.
- disponibilité : endpoint de vie indépendant du modèle et endpoint de
  readiness vérifiant le chargement des données et du pipeline ;
- cycle de vie : modèle chargé à la première requête ou au contrôle de
  readiness, avec verrou pour éviter plusieurs initialisations concurrentes.
- qualité : `scripts/evaluate_model.py` partage le pipeline d'inférence et
  produit des métriques sur un jeu de test stratifié, sans entraîner sur les
  exemples évalués ; il compare aussi une forêt aléatoire et une baseline Elo
  simple sur les mêmes exemples réservés au test ;
- validation des données : colonnes requises, catégories non vides, valeurs
  numériques finies et labels binaires sont vérifiés avant l'entraînement.
- supervision : `/metrics` expose les latences p50/p95/p99 des 1 000 dernières
  prédictions réussies au maximum ; le benchmark capture aussi les mêmes
  percentiles et les versions logicielles de l'environnement client.

## Préparation des données

`python -m scripts.prepare_brawl_data --limit 100000` télécharge uniquement un
échantillon reproductible du split `season55` et produit le CSV consommé par le
modèle. Les noms des brawlers sont conservés dans le dataset source mais cette
première base ne les encode pas encore ; ils constituent une extension prévue
pour mesurer l'impact de la dimension catégorielle.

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
la comparaison des latences de service et la mesure d'impact des six brawlers
comme variables catégorielles restent des expériences à mener avec un
échantillon réel, sur la même machine et le même protocole.
