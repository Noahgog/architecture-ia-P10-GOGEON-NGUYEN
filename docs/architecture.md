# Architecture cible

```mermaid
flowchart LR
    C[Client] -->|POST /predict| A[FastAPI]
    A --> V[Validation Pydantic]
    V --> P[One-hot encoding des catégories]
    P --> M[Pipeline : OneHotEncoder + LogisticRegression]
    D[(CSV 20k, SHA-256 épinglé)] -->|scripts/train_model.py, hors ligne| ART[(artifacts/model.joblib)]
    ART -.->|chargé au démarrage, empreinte vérifiée| M
    M --> Q[Postprocessing victoire + confiance]
    Q --> J[Réponse JSON + x-server-time-ms]
    B[Benchmark] -.->|/model/info : même modèle ? PID serveur| A
```

### Frontières de mesure

```mermaid
flowchart LR
    C1([Client : début api_ms]) --> U[Uvicorn : TCP + parsing HTTP]
    U --> SA([Début server_ms])
    SA --> V2[Lecture du corps + Pydantic]
    V2 --> TP[Thread pool AnyIO]
    TP --> MM[predict_proba : server_model_ms]
    MM --> S[Sérialisation JSON]
    S --> SB([Fin server_ms : en-têtes envoyés])
    SB --> C2([Client : fin api_ms])
```

- overhead framework = `server_ms − server_model_ms` ;
- overhead transport/client = `api_ms − server_ms` (inclut le parsing HTTP
  d'Uvicorn, hors application ASGI) ;
- overhead du service = `api_ms − server_model_ms`.

## Architecture matérielle et cible de déploiement

```mermaid
flowchart LR
    U[Utilisateur / navigateur] -->|HTTP local| API[FastAPI + scikit-learn]
    DATA[(CSV Ranked préparé)] -->|entraînement hors ligne| ART
    ART[(Artefact joblib 17 Kio)] -->|chargement 2,6 ms| API
    CPU[Campagnes API : Apple M5 secteur, référence<br/>Intel Core Ultra 7 155H, comparaison<br/>1 worker Uvicorn] --- API
    RAM[RSS serveur mesuré : M5 ≤ 172,92 MiB<br/>Intel ≤ 184,48 MiB] --- API
    BENCH[Client de benchmark CPU] -->|batch + concurrence contrôlée| API
```

- **Mesuré :** qualité et variantes sur macOS 27.0.1, Apple M5, 10 CPU
  logiques, 16 GiB (16/12). Les campagnes API du 17/12 couvrent l'Apple M5
  (macOS 27.3) et l'Intel Core Ultra 7 155H (6 P + 8 E + 2 LP-E cœurs,
  22 threads, Windows 11 build 26300, 15,4 GiB), chacune sur secteur et sur
  batterie. L'Apple M5 secteur est la référence de développement; l'Intel
  secteur est la comparaison à alimentation identique. API et benchmark
  s'exécutent sur le même hôte via loopback.
- **Résultats C1/B1 sur secteur :** Mac p95 2,0307 ms, 556,5097 req/s et pic
  RSS 172,86 MiB; Intel p95 32,7506 ms, 59,2478 req/s et RSS 182,91 MiB.
  Les deux cibles fonctionnelles (p95 ≤ 20 ms, débit ≥ 200 req/s) sont donc
  atteintes sur le Mac, mais pas sur l'Intel. Sur le Mac le débit C4/B1 est
  775,9405 req/s; sur l'Intel il est 258,3846 req/s.
- **Queue de transport :** la part des requêtes avec
  `api_ms − server_ms > 15 ms` est 0 % en Mac C1 et 0,03 % en Mac C4 sur
  secteur, contre 42,53 % en Intel C1 et 28,80 % en Intel C4. La cause exacte
  de cette différence n'est pas isolée; les plateformes et OS diffèrent.
- **Calcul :** CPU uniquement, `float64`, modèle scikit-learn synchrone; aucun
  GPU, CUDA, accélérateur ou FPGA n'est utilisé.
- **Calcul et mémoire du modèle :** 678 poids float64 (environ 5,4 Kio) ;
  une instance n'active que 8 caractéristiques one-hot, soit environ
  8 multiplications-additions par prédiction. La latence mesurée (environ
  1,3 ms sur secteur, quasi identique pour 1 ou 16 instances) est donc un
  coût fixe d'appel scikit-learn, pas du calcul.
- **Parallélisme :** les lots vectorisent les prédictions et amortissent ce
  coût fixe. Le benchmark compare 1 et 4 requêtes HTTP simultanées : sous
  concurrence 4, l'unique processus Python occupe 71 à 83 % d'un cœur,
  car le GIL sérialise la boucle d'événements et le thread pool. Le modèle
  n'active pas le parallélisme interne (`n_jobs=1` pour la variante forêt).
- **Cible :** prototype local, avec un Dockerfile fourni. L'image n'a pas été
  construite ni testée, Docker n'étant pas disponible sur le PC utilisé; les
  mesures sont donc natives et hors conteneur. Pour une cible edge, il faudrait
  reprofiler sur le matériel et le budget RAM réellement retenus. Aucun Cloud
  payant ni FPGA n'est requis pour ce service catégoriel.

## Baseline Brawl Stars

- modèle : `OneHotEncoder` pour le mode, la carte et les six brawlers, puis
  `LogisticRegression` ;
- service : un processus Uvicorn, endpoint synchrone `/predict` ;
- données : lignes du dataset ranked Hugging Face avec mode, carte, six brawlers
  et résultat du set ;
- protocole : mêmes entrées, mêmes tailles de batch, cinq échauffements puis
  200 mesures, deux répétitions par configuration ;
- mesures : médiane, p95, throughput, erreurs et overhead API ;
- charge : exécution séquentielle par défaut, avec un niveau de concurrence
  configurable pour mesurer le throughput sous charge.
- disponibilité : endpoint de vie indépendant du modèle et endpoint de
  readiness vérifiant le chargement des données et du pipeline ;
- cycle de vie : artefact `artifacts/model.joblib` chargé à la première
  requête ou au contrôle de readiness, avec verrou pour éviter plusieurs
  initialisations concurrentes. Son SHA-256 est comparé aux métadonnées avant
  `joblib.load`. `BRAWL_DATA_PATH` force un réentraînement depuis un CSV ;
  `/model/info` indique quelle source est servie.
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
  ressources client, et le CPU et le RSS du processus API dont le PID est
  publié par `/model/info`. Chaque réponse porte l'en-tête
  `x-server-time-ms`, qui permet de décomposer l'overhead du service.
- surveillance mémoire : `scripts/process_metrics.py` échantillonne le RSS de
  pointe toutes les 5 ms pendant les mesures; ce maximum échantillonné peut
  manquer un pic plus bref.

## Préparation des données

```bash
python -m scripts.prepare_brawl_data --limit 20000 \
  --shuffle-buffer-size 10000 --seed 42 \
  --output results/brawlstars_ranked_season56_20k.csv \
  --metadata-output results/evidence/dataset_manifest.json
```

Cette commande télécharge un échantillon du split `season56` à la révision
épinglée par défaut après un mélange en streaming à tampon borné et produit le
CSV consommé par le modèle, en conservant les six choix de brawlers et en
déduisant le vainqueur du résultat du set. Le seed et la taille du tampon sont
configurables; ce mélange ne constitue pas un tirage global aléatoire du
dataset. Le manifeste enregistre la révision, les paramètres, les comptes de
lignes/classes et l'empreinte SHA-256 du CSV. Le paramètre `--revision` permet
de choisir une autre version immuable du dataset.

## Évaluation du modèle

L'évaluation hors ligne utilise une séparation stratifiée, paramétrable avec
`--test-size` et `--random-state` via `python -m scripts.evaluate_model`.
Elle rapporte accuracy, balanced accuracy, précision, rappel, F1-score,
ROC-AUC et matrice de confusion. Utiliser un échantillon réel préparé avec
`python -m scripts.prepare_brawl_data` : les scores sur le petit CSV
pédagogique ne sont pas représentatifs.

## Variantes comparées

Le benchmark compare les batches 1, 4 et 16, ainsi que les concurrences 1 et 4.
Le throughput est calculé sur le temps réel écoulé, et non sur la somme des
latences individuelles; les résultats distinguent les requêtes HTTP/s des
instances prédites/s afin de rendre les batchs comparables.
`scripts/compare_models.py` compare Logistic
Regression et Random Forest sur le même split stratifié, avec qualité,
entraînement, latence, taille sérialisée et pic RSS du processus.
