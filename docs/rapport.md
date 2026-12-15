# Rapport - P10 IA as a Service avec FastAPI

## Sujet retenu

Prédire la victoire de l'équipe 1 avant un match classé de Brawl Stars à partir
du mode, de la carte et des agrégats d'Elo et de niveau de pouvoir des deux
équipes. Le dataset source est
[EliF77/brawlstars-ranked](https://huggingface.co/datasets/EliF77/brawlstars-ranked).

La base utilise un échantillon CSV local pour démarrer rapidement. Les résultats
de performance doivent être produits avec un échantillon préparé par
`python -m scripts.prepare_brawl_data`, et non avec l'échantillon pédagogique
versionné.

## 1. Cahier des charges

Décrire l'API, le format d'entrée/sortie, les contraintes de latence, throughput, mémoire et reproductibilité.

## 2. Protocole expérimental

| Élément | Valeur |
|---|---|
| Machine / CPU | À compléter |
| GPU | À compléter |
| OS | À compléter |
| Python / dépendances | Voir `requirements.txt` |
| Nombre de requêtes | À compléter |
| Batch sizes | 1, 4, 16 |
| Précision | float64 dans la baseline |

Conserver avec chaque exécution le JSON de métadonnées produit par le
benchmark : il précise notamment la version de Python, les versions logicielles
et le nombre de CPU logiques. Les mesures CPU/RSS du script concernent le
processus client qui génère la charge, et non le serveur API.

## 3. Résultats

Évaluer d'abord les variantes avec
`python -m scripts.evaluate_model --test-size 0.2 --random-state 42`. Reporter
les métriques de classification de la régression logistique, de la forêt
aléatoire et de la baseline Elo du JSON, ainsi que leurs écarts, en précisant
le fichier de données et les paramètres de séparation. Toutes les variantes
sont évaluées sur le même jeu de test. Compléter la comparaison par les mesures
de latence du benchmark API ; ne pas interpréter les métriques du petit
échantillon pédagogique comme une estimation de qualité réelle.

Copier ici le tableau produit par `python -m scripts.benchmark` (latences
p50/p95/p99, throughput, taux d'erreur et ressources du client) et ajouter un
graphique latence/throughput.

## 4. Analyse de l'overhead

Calculer `latence API - latence modèle` et commenter la part relative du service.

## 5. Goulot d'étranglement et optimisation

Identifier le goulot mesuré. La comparaison qualité régression logistique /
forêt aléatoire est produite sur le même split par le script d'évaluation. Pour
la latence et le throughput, comparer les résultats API selon la taille de
batch et la concurrence avec le même protocole, sans extrapoler depuis
l'échantillon pédagogique.

## 6. Déploiement et supervision

Décrire l'image Docker ou le processus Uvicorn, les health checks, logs,
métriques de latence p50/p95/p99, throughput, taux d'erreur, CPU, mémoire et
dérive des entrées. L'endpoint `/metrics` fournit les percentiles de latence
modèle sur une fenêtre glissante bornée aux 1 000 dernières requêtes réussies.

## 7. Conclusion d'ingénierie

- principal goulot :
- compromis accuracy / latence / mémoire / throughput :
- architecture retenue et justification :
- prochaine amélioration :
