# P10 - IA as a Service avec FastAPI

Base reproductible pour étudier le passage d'un modèle léger à une API
d'inférence. Le cas d'usage actuel est la prédiction de la victoire de l'équipe
1 dans un match classé de Brawl Stars.

## Architecture

```mermaid
flowchart LR
    C[Client / benchmark] --> A[FastAPI /predict]
    A --> P[Validation + preprocessing]
    P --> M[OneHotEncoder + Logistic Regression]
    M --> Q[Postprocessing]
    Q --> R[JSON response]
```

## Démarrage rapide

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Puis ouvrir `http://127.0.0.1:8000/` pour utiliser le formulaire interactif,
ou `http://127.0.0.1:8000/docs` pour tester directement les endpoints.

Les endpoints de santé sont séparés : `/health` vérifie que le processus est
vivant, tandis que `/health/ready` vérifie que les données d'entraînement sont
présentes et que le modèle peut être chargé.

Les métriques cumulées du processus sont disponibles sur `GET /metrics` :

- nombre de requêtes `/predict` ;
- nombre d'erreurs de prédiction ;
- latence totale et moyenne du modèle ;
- latences p50, p95 et p99 des 1 000 dernières prédictions réussies au maximum.
  Cette fenêtre bornée fournit une indication opérationnelle sans faire
  croître la mémoire au fil du temps.

## Préparer les données Brawl Stars

Le dépôt contient un petit échantillon de démarrage pour lancer l'API sans
télécharger plusieurs millions de lignes. Pour préparer un échantillon réel
depuis [EliF77/brawlstars-ranked](https://huggingface.co/datasets/EliF77/brawlstars-ranked),
lancer :

```powershell
python -m scripts.prepare_brawl_data `
  --limit 20000 `
  --output results/brawlstars_ranked_season56_20k.csv `
  --revision 413456f142b8e9a14d96da65ab9e51a0e25ea922
```

La révision par défaut du dataset est épinglée et peut être remplacée avec
`--revision`. Le CSV est généré sous `results/` pour ne pas écraser
l'échantillon pédagogique versionné. `BRAWL_DATA_PATH` permet de sélectionner
ce fichier pour l'API ou le benchmark.

## Évaluer la qualité du modèle

Après avoir préparé le CSV, lancer une évaluation hors ligne avec une
séparation stratifiée entraînement/test :

```powershell
python -m scripts.evaluate_model --data results/brawlstars_ranked_season56_20k.csv --test-size 0.2 --random-state 42 --output results/evaluation.json
```

Le rapport JSON comprend ces métriques pour le modèle actuel (régression
logistique), une forêt aléatoire et une baseline majoritaire (toujours prédire
le résultat le plus fréquent dans les données d'entraînement). Il expose aussi
les écarts entre les méthodes sur les mêmes exemples de test stratifiés. Le jeu
de démarrage versionné est uniquement pédagogique ; ses métriques ne
représentent pas la qualité du modèle sur des matchs réels.

## Exemple de requête

```powershell
Invoke-RestMethod `
  -Uri http://127.0.0.1:8000/predict `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"instances":[{"mode":"brawlBall","map":"Sneaky Fields","team_1_brawlers":["shelly","colt","nita"],"team_2_brawlers":["el primo","poco","rosa"]}]}'
```

Le formulaire répartit les 24 cartes de référence selon le mode sélectionné,
affiche un portrait pour chaque brawler et demande le score Ranked de chaque
joueur. Il calcule la moyenne de chaque équipe et affiche le badge du rang
(Bronze, Argent, Or, Diamant, Mythique, Légendaire, Masters ou Pro). Le score
Ranked moyen est fourni à titre indicatif et ne participe pas à la prédiction,
qui utilise le mode, la carte et les six choix de brawlers.

## Benchmark

Avec l'API démarrée dans un terminal :

```powershell
python -m scripts.benchmark --url http://127.0.0.1:8000/predict --requests 200 --batch-sizes 1,4,16 --server-pid 1234
```

Vérifier d'abord que `/health/ready` répond, puis remplacer `1234` par le PID
du processus Uvicorn local pour mesurer aussi les ressources du serveur. Sans
`--server-pid`, les champs CPU/RSS du serveur restent vides. Pour mesurer la
montée en charge, ajouter `--concurrency 4`; la valeur par défaut (`1`)
conserve le benchmark séquentiel. Le script exclut une requête d'échauffement
avant chaque série de mesures. Définir `BRAWL_DATA_PATH` vers le CSV préparé
dans les deux terminaux (serveur et benchmark) pour que le modèle seul et
l'API utilisent les mêmes données.

Le script mesure :

- latence modèle seul et latence HTTP bout-en-bout (p50, p95 et p99) ;
- overhead du service ;
- throughput ;
- taux d'erreur ;
- compteurs `/metrics` incluant aussi les erreurs de validation HTTP 422 sur
  `/predict` ;
- CPU et mémoire résidente (RSS) du générateur de charge ;
- CPU moyen et mémoire RSS observés sur le processus serveur lorsqu'un PID est
  fourni. Le CPU est calculé pendant la série et le RSS est un instantané à la
  fin.

Les résultats sont écrits dans `results/benchmark_*.csv`. Le protocole exécuté,
le tableau comparatif et la conclusion sont documentés dans `docs/rapport.md`.
Le fichier JSON associé conserve aussi le PID du serveur (si fourni), la
version de Python, les versions des dépendances principales et le nombre de
CPU logiques pour faciliter la reproductibilité.

## Reproductibilité

Les mesures doivent préciser la machine, le système, Python, les versions des dépendances, la taille de batch et le nombre de répétitions. Le script capture automatiquement une partie de ces informations dans `results/`.

## Structure

```text
app/
  main.py          API FastAPI
  brawl_model.py   modèle et preprocessing Brawl Stars
  model.py         baseline historique Iris
scripts/
  benchmark.py     charge et comparaison modèle/API
  evaluate_model.py évaluation stratifiée hors ligne du modèle
  prepare_brawl_data.py prépare un échantillon Hugging Face
data/
  brawlstars_ranked_sample.csv échantillon minimal de démarrage
docs/
  architecture.md  schéma et choix
  rapport.md       trame du rapport final
results/           CSV générés localement
```

## Limites de la base

Le CSV versionné est un échantillon pédagogique minimal. Il doit être
remplacé par un échantillon réel préparé avec `prepare_brawl_data.py` avant
toute analyse de performance ou de qualité. Les valeurs de benchmark sont à
produire sur votre machine ; elles ne doivent pas être inventées ni comparées
entre machines différentes.
