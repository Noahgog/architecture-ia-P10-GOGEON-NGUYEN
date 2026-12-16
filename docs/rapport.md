# Rapport - P10 IA as a Service avec FastAPI

## Résumé et cahier des charges

Le service prédit si l'équipe 1 gagne un set Ranked à partir du mode, de la
carte et des trois brawlers de chaque équipe. Le client envoie une requête
`POST /predict`; l'API valide les six choix, applique le prétraitement
catégoriel, exécute une régression logistique, puis renvoie le label, la
confiance du modèle et la latence d'inférence. Les scores Ranked affichés par
le formulaire sont indicatifs et ne sont pas des variables du modèle.

Le sujet ne fixe pas de SLA chiffré. L'expérience mesure donc le compromis
latence / débit / erreurs au lieu de déclarer arbitrairement un seuil de
production. L'API accepte une ou plusieurs instances par requête; les mesures
ci-dessous distinguent la taille du batch et le nombre de requêtes simultanées.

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
[`architecture.md`](architecture.md). Le dépôt fournit aussi un `Dockerfile`
avec un health check sur `/health/ready`; les mesures présentées ici sont
prises avec Uvicorn local, pas dans un conteneur.

## Données et reproductibilité

Les expériences utilisent le dataset public
[`EliF77/brawlstars-ranked`](https://huggingface.co/datasets/EliF77/brawlstars-ranked),
configuration `season56`, révision
`413456f142b8e9a14d96da65ab9e51a0e25ea922`. Le script lit les 20 000 premières
entrées du flux et écarte les lignes sans trois choix complets ou avec un
résultat de set indécis : **19 875 lignes valides**, couvrant 6 modes, 24
cartes et 108 brawlers distincts. Les classes sont proches de l'équilibre :
9 837 défaites et 10 038 victoires de l'équipe 1.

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

Le benchmark exclut une requête d'échauffement par taille de batch. `PID_UVICORN`
est le PID du processus serveur local; sans ce paramètre, les métriques CPU/RSS
du serveur ne sont pas disponibles. Le script conserve les résultats CSV et
JSON dans `results/`, exclus de Git; les valeurs agrégées de cette exécution
sont consignées ci-dessous.

## Protocole expérimental

| Paramètre | Valeur |
|---|---|
| Machine / processeur | macOS 27.0.1, ARM, 10 CPU logiques |
| GPU | Non utilisé; inférence scikit-learn sur CPU |
| Python | 3.9.6 |
| FastAPI / scikit-learn / NumPy | 0.115.6 / 1.6.1 / 2.0.2 |
| Datasets / Requests / psutil | 3.2.0 / 2.32.3 / 6.1.1 |
| Données | `season56`, révision épinglée, 19 875 lignes valides |
| Séparation qualité | Stratifiée, 80/20, `random_state=42` |
| Précision numérique | `float64`, valeur par défaut des encodeurs et estimateurs scikit-learn utilisés |
| Benchmark | 200 requêtes par batch, 2 exécutions, concurrence 1 puis 4 |
| Batch sizes | 1, 4 et 16 instances par requête |

Les mesures API sont faites sur loopback. Le débit est en requêtes HTTP/s
(chaque requête peut contenir plusieurs instances), pas en matchs/s. Les
percentiles et le débit des tableaux sont des plages min–max des deux
exécutions; ils ne constituent pas un intervalle de confiance.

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

## Latence, overhead, débit et erreurs

Les plages p50/p95/p99 et l'écart de p50 (API moins modèle) résument deux
exécutions de 200 requêtes pour chaque combinaison.

| Concurrence | Batch | Modèle p50 / p95 / p99 (ms) | API p50 / p95 / p99 (ms) | Écart p50 API−modèle (ms) |
|---:|---:|---:|---:|---:|
| 1 | 1 | 1,62–1,65 / 1,78–1,82 / 2,21–2,30 | 3,12–4,13 / 4,07–8,85 / 5,30–11,77 | 1,47–2,51 |
| 1 | 4 | 1,63–1,89 / 1,69–3,42 / 1,72–3,93 | 3,12–3,17 / 3,36–3,87 / 4,18–5,05 | 1,28–1,49 |
| 1 | 16 | 1,66–1,70 / 2,16–2,35 / 2,42–2,76 | 3,23–3,62 / 3,61–9,75 / 3,98–20,21 | 1,53–1,96 |
| 4 | 1 | 1,59–1,61 / 1,64–1,66 / 1,68–1,69 | 10,35–10,54 / 12,49–12,59 / 13,23–13,35 | 8,76–8,93 |
| 4 | 4 | 1,59–1,60 / 1,64 / 1,66–1,69 | 9,84–9,91 / 12,27–12,80 / 13,40–40,21 | 8,25–8,32 |
| 4 | 16 | 1,63–1,65 / 1,68–1,70 / 1,72–1,75 | 10,70–11,26 / 12,69–14,27 / 13,76–15,29 | 9,07–9,62 |

Les deux exécutions n'ont enregistré **aucune erreur HTTP** (0 %). Le tableau
ci-dessous donne le débit et les ressources relevées pendant les mêmes
exécutions. Le CPU serveur est mesuré par `psutil` sur le processus Uvicorn;
le RSS est un instantané à la fin de chaque série, pas un pic mémoire.

| Concurrence | Batch | Débit HTTP (req/s) | CPU serveur (%) | RSS serveur (MiB) | CPU client (%) | RSS client (MiB) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 200–300 | 62–66 | 138–184 | 30 | 168 |
| 1 | 4 | 301–312 | 67 | 138–184 | 30 | 168 |
| 1 | 16 | 181–299 | 53–67 | 138–167 | 24–29 | 168 |
| 4 | 1 | 382–396 | 81–84 | 138–167 | 40–41 | 168 |
| 4 | 4 | 385–411 | 88 | 159–167 | 39–42 | 168 |
| 4 | 16 | 352–381 | 85 | 159–167 | 39–40 | 168 |

![Débit HTTP et latence p50 pour les deux niveaux de concurrence](benchmark_latency_throughput.svg)

Le modèle seul reste autour de 1,6 ms au p50. En séquentiel, l'overhead de
l'API est de l'ordre de 1,3 à 2,5 ms; à concurrence 4, il monte à 8,2–9,6 ms.
La concurrence augmente le débit moyen (par exemple environ 250 à 389 req/s
pour batch 1), mais fait monter le p50 API d'environ 3,6 à 10,4 ms. Les
percentiles p99 variables, dont un maximum observé de 40,21 ms pour le batch 4
concurrent, montrent qu'il faut répéter les mesures sur une machine isolée
avant de fixer un SLA.

## Goulot, déploiement et supervision

Le coût du modèle n'est pas le seul facteur limitant : le traitement HTTP et la
concurrence contribuent fortement à la latence bout-en-bout. À concurrence 4,
le CPU serveur mesuré atteint 81–88 %; l'augmentation du débit se paie donc en
latence et en ressources. Le test ne permet pas de séparer précisément le coût
du réseau loopback, de FastAPI et de l'ordonnancement Uvicorn.

Le déploiement proposé est le conteneur `Dockerfile` exécutant Uvicorn, avec
`/health` pour la vivacité et `/health/ready` pour valider le chargement du
modèle. L'image actuelle embarque uniquement le CSV pédagogique; pour servir
le dataset préparé, il faut monter le CSV dans le conteneur et définir
`BRAWL_DATA_PATH` sur son chemin interne. Les mesures de ce rapport sont
locales, hors conteneur. `GET /metrics` expose les compteurs de requêtes et
d'erreurs (y compris les erreurs de validation HTTP 422 sur `/predict`) ainsi
que les latences modèle; les différences de compteurs dans le temps donnent le
débit et le taux d'erreur. En production, compléter ces métriques par le
CPU/RSS du conteneur, la latence API bout-en-bout et la distribution des modes,
cartes et brawlers pour détecter une dérive d'entrées. La dérive du modèle
n'est pas encore calculée par le service.

## Conclusion d'ingénierie

- **Goulot principal :** overhead HTTP / ordonnancement sous concurrence,
  puis CPU serveur; le modèle seul est nettement plus rapide que le chemin API.
- **Compromis retenu :** conserver la régression logistique dans l'API pour sa
  simplicité. La forêt aléatoire gagne 2,16 points d'accuracy sur ce split,
  mais son ROC-AUC est presque identique et sa latence/mémoire ne sont pas
  comparées ici.
- **Architecture :** pipeline scikit-learn léger derrière une API FastAPI
  synchrone, avec requêtes batchées possibles, health checks et métriques
  bornées.
- **Prochaine amélioration :** évaluer sur davantage de saisons avec une
  séparation temporelle ou groupée, ajouter des caractéristiques de synergie
  entre brawlers, calibrer les confiances, puis mesurer la variante forêt
  aléatoire en latence et mémoire avant de choisir le modèle déployé.

**Limites :** l'échantillon utilise les 20 000 premières entrées du flux, pas
un tirage aléatoire global; l'évaluation est un seul holdout et les résultats
restent exploratoires. Les deux répétitions locales ne remplacent pas une
campagne statistique longue. Le jeu pédagogique de 12 lignes versionné sert
uniquement au démarrage rapide et n'est pas utilisé pour les métriques
ci-dessus.
