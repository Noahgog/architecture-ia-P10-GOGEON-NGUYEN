# Rapport - P10 IA as a Service avec FastAPI

## Résumé et cahier des charges

Le service prédit si l'équipe 1 gagne un set Ranked à partir du mode, de la
carte et des trois brawlers de chaque équipe. Le client envoie une requête
`POST /predict`; l'API valide les six choix, applique le prétraitement
catégoriel, exécute une régression logistique, puis renvoie le label, la
confiance du modèle et la latence d'inférence. Les scores Ranked affichés par
le formulaire sont indicatifs et ne sont pas des variables du modèle.

Le sujet ne fixe pas de SLA chiffré. Pour cette campagne, les cibles de
pilotage retenues sont : balanced accuracy ≥ 55 % sur le holdout; p95 API ≤
20 ms, débit ≥ 200 requêtes/s et pic RSS serveur ≤ 256 MiB en batch 1 /
concurrence 1; erreurs HTTP ≤ 1 % sur les requêtes valides. Elles ont été
formalisées le 16/12/2026, après une première campagne exploratoire : elles ne
sont pas préenregistrées et le gate G0 est donc partiel. L'API accepte plusieurs
instances par requête; les mesures distinguent taille de batch et concurrence.

## Architecture

```mermaid
flowchart LR
    C[Client / formulaire] -->|POST /predict| A[FastAPI]
    A --> V[Validation Pydantic]
    V --> P[OneHotEncoder: mode, carte, 6 brawlers]
    D[(CSV local)] -.->|entraînement au démarrage| P
    P --> M[Logistic Regression]
    M --> Q[Label + confiance + latence]
    Q --> R[Réponse JSON]
    B[Benchmark] -.->|PID facultatif: CPU / RSS| A
```

Le détail du déploiement, des endpoints de santé et de la supervision est dans
[`architecture.md`](architecture.md). La machine mesurée est un Mac Apple M5
avec 10 CPU logiques et 16 GiB de RAM. L'inférence utilise le CPU,
`float64`, sans GPU/CUDA/FPGA; les appels à l'API sont faits sur loopback.
Le dépôt fournit aussi un `Dockerfile` avec un health check sur
`/health/ready`; les mesures présentées ici sont prises avec Uvicorn local,
pas dans un conteneur.

## Données et reproductibilité

Les expériences utilisent le dataset public
[`EliF77/brawlstars-ranked`](https://huggingface.co/datasets/EliF77/brawlstars-ranked),
configuration `season56`, révision
`413456f142b8e9a14d96da65ab9e51a0e25ea922`. Le script lit les 20 000 premières
entrées du flux et écarte les lignes sans trois choix complets ou avec un
résultat de set indécis : **19 875 lignes valides**, couvrant 6 modes, 24
cartes et 108 brawlers distincts. Les classes sont proches de l'équilibre :
9 837 défaites et 10 038 victoires de l'équipe 1. La carte du dataset indique
une licence MIT; les marques et assets Brawl Stars restent la propriété de
leurs ayants droit.

Reproduire la préparation, l'évaluation et le service mesuré :

```bash
python -m scripts.prepare_brawl_data \
  --limit 20000 \
  --output results/brawlstars_ranked_season56_20k.csv \
  --revision 413456f142b8e9a14d96da65ab9e51a0e25ea922

python -m scripts.evaluate_model \
  --data results/brawlstars_ranked_season56_20k.csv \
  --test-size 0.2 --random-state 42 \
  --output results/evaluation_season56_20k.json

python -m scripts.compare_models \
  --model logistic --data results/brawlstars_ranked_season56_20k.csv
python -m scripts.compare_models \
  --model random_forest --data results/brawlstars_ranked_season56_20k.csv

BRAWL_DATA_PATH=results/brawlstars_ranked_season56_20k.csv \
  uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Dans un second terminal, attendre que `/health/ready` réponde puis lancer
deux fois chaque configuration pour comparer les répétitions :

```bash
python -m scripts.benchmark \
  --url http://127.0.0.1:8000/predict --requests 200 \
  --batch-sizes 1,4,16 --concurrency 1 --server-pid <PID_UVICORN>

python -m scripts.benchmark \
  --url http://127.0.0.1:8000/predict --requests 200 \
  --batch-sizes 1,4,16 --concurrency 4 --server-pid <PID_UVICORN>
```

Chaque série effectue cinq échauffements et 200 mesures par taille de batch.
`PID_UVICORN` est le PID du processus serveur local; sans ce paramètre, les
métriques CPU/RSS du serveur ne sont pas disponibles. Les CSV/JSON bruts de
cette campagne sont archivés dans `results/evidence/`.

## Protocole expérimental

| Paramètre | Valeur |
|---|---|
| Machine / processeur | macOS 27.0.1, Apple M5, 10 CPU logiques |
| RAM physique déclarée par l'OS | 16 GiB |
| GPU | Non utilisé; inférence scikit-learn sur CPU |
| Python | 3.9.6 |
| FastAPI / scikit-learn / NumPy | 0.115.6 / 1.6.1 / 2.0.2 |
| Datasets / Requests / psutil | 3.2.0 / 2.32.3 / 6.1.1 |
| Données | `season56`, révision épinglée, 19 875 lignes valides |
| Séparation qualité | Stratifiée, 80/20, `random_state=42`; 15 900 entraînement / 3 975 test |
| Précision numérique | `float64`, valeur par défaut des encodeurs et estimateurs scikit-learn utilisés |
| Benchmark API | 5 échauffements, 200 requêtes par batch, 2 exécutions, concurrence 1 puis 4 |
| Comparaison modèles | 5 échauffements, 200 prédictions unitaires chronométrées par modèle |
| Batch sizes | 1, 4 et 16 instances par requête |

Les mesures API sont faites sur loopback. La latence est mesurée par requête
HTTP, y compris pour les batchs; le débit est rapporté à la fois en requêtes
HTTP/s et en instances (matchs) prédites/s. Les percentiles et le débit des
tableaux sont des plages min–max des deux exécutions; ils ne constituent pas
un intervalle de confiance.

## Qualité de classification

Les trois estimateurs utilisent le même split stratifié et les mêmes lignes
d'entraînement/test. La baseline majoritaire prédit la classe la plus
fréquente dans l'entraînement.

| Modèle | Accuracy | Balanced accuracy | Précision | Rappel | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Régression logistique | 53,61 % | 53,62 % | 54,18 % | 52,89 % | 53,53 % | 56,72 % |
| Forêt aléatoire (200 arbres) | 55,77 % | 55,76 % | 56,17 % | 56,67 % | 56,42 % | 56,89 % |
| Baseline majoritaire | 50,52 % | 50,00 % | 50,52 % | 100,00 % | 67,12 % | 50,00 % |

Sur ce split, la forêt aléatoire améliore l'accuracy de 2,16 points par rapport
à la régression logistique, mais son ROC-AUC n'augmente que de 0,16 point. Les
deux modèles restent modestes; les scores ne justifient pas de présenter la
prédiction comme une certitude.

## Comparaison des variantes

Chaque modèle est lancé dans un processus distinct, entraîné sur le même split
et testé sur les mêmes exemples. Le pic RSS est échantillonné toutes les 5 ms
pendant entraînement, inférence et sérialisation; il inclut l'interpréteur,
les bibliothèques et le dataset, et peut refléter le tampon temporaire du
pickle. La latence unitaire est mesurée directement sur `pipeline.predict_proba`
(sans enveloppe HTTP ou post-traitement). La taille est celle d'un pickle
diagnostique, non chargé par l'application.

| Variante | Accuracy | Balanced accuracy | Entraînement (s) | Inférence p50/p95 (ms) | Débit modèle (prédictions/s) | Pickle (octets) | Pic RSS process (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 53,61 % | 53,62 % | 0,0649 | 1,6327 / 1,7593 | 603,55 | 12 995 | 175,61 |
| Random Forest, 200 arbres | 55,77 % | 55,76 % | 9,8388 | 8,5391 / 8,7302 | 117,12 | 211 478 873 | 602,58 |

Les pipelines ont chacun 678 caractéristiques après one-hot encoding. La
régression logistique utilise `C=1`, `class_weight=balanced`, `max_iter=500`;
la forêt utilise 200 arbres, `class_weight=balanced_subsample` et `n_jobs=1`.
La forêt gagne 2,16 points d'accuracy mais est environ 5,2 fois plus lente en
p50, son pickle fait 211 MB et son pic RSS process est 3,4 fois plus haut.
L'API conserve donc la régression logistique; le faible gain prédictif ne
justifie pas le coût observé. La cible exploratoire de 55 % balanced accuracy
est atteinte par la forêt mais pas par le modèle actuellement déployé.

## Latence, overhead, débit et erreurs

Les plages p50/p95/p99 et l'écart de p50 (API moins modèle) résument deux
exécutions de 200 requêtes pour chaque combinaison.

| Concurrence | Batch | Modèle p50 / p95 / p99 (ms) | API p50 / p95 / p99 (ms) | Écart p50 API−modèle (ms) |
|---:|---:|---:|---:|---:|
| 1 | 1 | 0,99–0,99 / 1,05–1,05 / 1,08–1,08 | 3,10–3,10 / 3,26–3,36 / 3,42–3,63 | 2,09–2,11 |
| 1 | 4 | 1,00–1,00 / 1,05–1,18 / 1,08–1,45 | 3,11–3,11 / 3,22–3,24 / 3,29–3,32 | 2,11–2,12 |
| 1 | 16 | 1,02–1,03 / 1,05–1,06 / 1,11–1,12 | 3,21–3,21 / 3,32–3,35 / 3,37–3,85 | 2,18–2,19 |
| 4 | 1 | 0,99–1,00 / 1,04–1,23 / 1,07–1,41 | 10,39–11,14 / 12,29–13,71 / 12,97–14,82 | 9,40–10,14 |
| 4 | 4 | 0,99–1,00 / 1,01–1,02 / 1,06–1,07 | 9,98–10,09 / 12,29–12,47 / 12,76–47,57 | 8,99–9,09 |
| 4 | 16 | 1,02–1,02 / 1,06–1,20 / 1,11–1,40 | 10,75–11,08 / 13,03–13,11 / 13,48–14,25 | 9,73–10,06 |

Les deux exécutions n'ont enregistré **aucune erreur HTTP** (0 %). Le tableau
ci-dessous donne le débit et les ressources relevées pendant les mêmes
exécutions. Le CPU est le pourcentage du processus psutil normalisé à un cœur
logique (100 % correspond à un cœur). Le RSS de pointe est échantillonné toutes
les 5 ms, pas obtenu par trace matérielle continue.

| Concurrence | Batch | Débit HTTP (req/s) | Débit (instances/s) | CPU serveur (%) | Pic RSS serveur (MiB) | Pic RSS client (MiB) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 315 | 315 | 66–67 | 183,5–183,6 | 157,4–157,7 |
| 1 | 4 | 315 | 1 260–1 264 | 67 | 183,5–183,6 | 157,5–157,8 |
| 1 | 16 | 305 | 4 878–4 890 | 67–68 | 183,6 | 157,6–157,9 |
| 4 | 1 | 354–391 | 354–391 | 79–82 | 183,8 | 157,7–157,8 |
| 4 | 4 | 382–407 | 1 527–1 628 | 87–90 | 183,8 | 157,8–158,0 |
| 4 | 16 | 365–375 | 5 837–6 003 | 84–87 | 183,8 | 157,9–158,1 |

![Débit HTTP et latence p50 pour les deux niveaux de concurrence](benchmark_latency_throughput.svg)

Le modèle seul reste autour de 1 ms au p50 dans cette campagne; la comparaison
des variantes mesure séparément `pipeline.predict_proba` (voir ci-dessus).
En séquentiel, l'écart de p50 API−modèle est de 2,09 à 2,19 ms; à concurrence
4, il atteint 8,99 à 10,14 ms. La concurrence et les batchs augmentent le
débit de prédictions, mais font monter le p50 API à environ 10–11 ms. Le p99
maximal observé est 47,57 ms (batch 4, concurrence 4); répéter les mesures sur
une machine isolée avant tout SLA.

## Goulot, déploiement et supervision

Le coût du modèle n'est pas le seul facteur limitant : le traitement HTTP et la
concurrence contribuent fortement à la latence bout-en-bout. À concurrence 4,
le CPU serveur mesuré atteint 79–90 % d'un cœur logique; l'augmentation du
débit se paie donc en latence et en ressources. Le test ne permet pas de
séparer précisément le coût du réseau loopback, de FastAPI et de
l'ordonnancement Uvicorn.

Le déploiement proposé est le conteneur `Dockerfile` exécutant Uvicorn, avec
`/health` pour la vivacité et `/health/ready` pour valider le chargement du
modèle. L'image actuelle embarque uniquement le CSV pédagogique; pour servir
le dataset préparé, il faut monter le CSV dans le conteneur et définir
`BRAWL_DATA_PATH` sur son chemin interne. Les mesures de ce rapport sont
locales, hors conteneur. `GET /metrics` expose les compteurs de requêtes et
d'erreurs (y compris les erreurs de validation HTTP 422 sur `/predict`) ainsi
que les latences modèle; les différences de compteurs dans le temps donnent le
débit et le taux d'erreur. La cible de monitoring est un taux d'erreur ≤ 1 %;
`scripts/monitoring_smoke.py` envoie cinq entrées volontairement invalides,
observe un taux de 100 % et déclenche l'alerte (preuve :
[`monitoring_smoke.json`](../results/evidence/monitoring_smoke.json)). Action
proposée : diagnostiquer le schéma/payload client et suspendre un déploiement
si le seuil persiste. En production, compléter ces métriques par le CPU/RSS du
conteneur, la latence API bout-en-bout et la distribution des modes, cartes et
brawlers pour détecter une dérive d'entrées. La dérive du modèle n'est pas
encore calculée par le service.

## Conclusion d'ingénierie

- **Goulot principal :** overhead HTTP / ordonnancement sous concurrence,
  puis CPU serveur; le modèle seul est nettement plus rapide que le chemin API.
- **Compromis retenu :** conserver la régression logistique dans l'API pour sa
  simplicité. La forêt aléatoire gagne 2,16 points d'accuracy sur ce split,
  mais son p50 est 5,2 fois plus lent et son pic RSS process 3,4 fois plus haut.
- **Architecture :** pipeline scikit-learn léger derrière une API FastAPI
  synchrone, avec requêtes batchées possibles, health checks et métriques
  bornées.
- **Prochaine amélioration :** évaluer sur davantage de saisons avec une
  séparation temporelle ou groupée, ajouter des caractéristiques de synergie
  entre brawlers et calibrer les confiances.

**Limites :** l'échantillon utilise les 20 000 premières entrées du flux, pas
un tirage aléatoire global; l'évaluation est un seul holdout et les résultats
restent exploratoires. Les deux répétitions locales ne remplacent pas une
campagne statistique longue. Le jeu pédagogique de 12 lignes versionné sert
uniquement au démarrage rapide et n'est pas utilisé pour les métriques
ci-dessus.
