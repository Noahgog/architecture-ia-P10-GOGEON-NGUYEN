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
- **Résultats C1/B1 sur secteur :** Mac p95 2,03 ms, 557 req/s et pic
  RSS 172,86 MiB; Intel p95 32,75 ms, 59 req/s et RSS 182,91 MiB.
  Les deux cibles fonctionnelles (p95 ≤ 20 ms, débit ≥ 200 req/s) sont donc
  atteintes sur le Mac, mais pas sur l'Intel. Sur le Mac le débit C4/B1 est
  776 req/s; sur l'Intel il est 258 req/s.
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
  coût fixe. Sous concurrence 4, un worker unique occupe 92 à 95 % d'un cœur
  sur l'Apple M5 et 71 à 83 % sur l'Intel, car le GIL sérialise la boucle
  d'événements et le thread pool. La variante `--workers 2/4`, mesurée sur
  l'Intel, réduit l'overhead framework mais augmente peu le débit (voir le
  rapport). Le modèle n'active pas le parallélisme interne (`n_jobs=1` pour
  la variante forêt).
- **Cible :** prototype local, avec un Dockerfile fourni. L'image n'a pas été
  construite ni testée, Docker n'étant pas disponible sur le PC utilisé; les
  mesures sont donc natives et hors conteneur. Pour une cible edge, il faudrait
  reprofiler sur le matériel et le budget RAM réellement retenus (voir
  « Budgets et choix matériel » ci-dessous).

## Budgets et choix matériel

Cette section sépare ce qui a été **mesuré** sur nos machines de ce qui est
**estimé** pour des cibles que nous n'avons pas testées.

### Budget mémoire

| Élément | Valeur | Type |
|---|---:|---|
| Poids du modèle | 678 coefficients + 1 biais en float64, soit 5,4 Kio | calculé |
| Artefact `model.joblib` (pipeline complet, catégories comprises) | 17 473 octets | mesuré |
| RSS du processus API, 1 worker | 173 MiB (Apple M5), 183 MiB (Intel) | mesuré |
| RSS de l'arbre de processus, 1 / 2 / 4 workers (Intel) | 190 / 383 / 731 MiB | mesuré |

Le modèle pèse moins de 0,01 % de la mémoire du processus : l'essentiel des
173 MiB est l'interpréteur Python, NumPy, SciPy, scikit-learn, FastAPI et
Uvicorn. Chaque worker supplémentaire recharge toute cette pile ; c'est donc
le nombre de workers, et non le modèle, qui fixe le budget RAM.

### Budget de calcul

Après le one-hot, une prédiction n'active que 8 des 678 caractéristiques :
la régression logistique fait environ **8 multiplications-additions** plus
une sigmoïde, soit quelques dizaines de nanosecondes de calcul utile. Le
modèle seul mesure pourtant 0,84 ms (Apple M5) et 1,30 ms (Intel) par appel,
quel que soit le batch : ce temps est le coût fixe de scikit-learn (validation,
`ColumnTransformer`, conversion des listes en tableaux d'objets). Côté
service, un worker consomme environ 1,1 ms de CPU par requête sur l'Apple M5
(64 % d'un cœur à 557 req/s, mesuré). Le goulot est donc logiciel (Python et
le coût fixe par appel), pas arithmétique.

### Edge : Raspberry Pi 5 (estimé, non mesuré)

Le [Raspberry Pi 5](https://www.raspberrypi.com/products/raspberry-pi-5/)
embarque 4 cœurs Cortex-A76 à 2,4 GHz et 2 à 16 Go de RAM, pour une
consommation annoncée d'environ 12 W en charge
([IEEE Spectrum](https://spectrum.ieee.org/raspberry-pi-5-2665855779)).

- **Mémoire :** 173 MiB par worker tiennent largement dans la version 2 Go,
  même avec 2 ou 3 workers.
- **Calcul :** un cœur Cortex-A76 est nettement moins rapide qu'un cœur
  Apple M5. En supposant un facteur 3 à 5 (ordre de grandeur, non mesuré),
  un worker servirait de l'ordre de 100 à 200 req/s avec une latence
  médiane de quelques millisecondes : la cible p95 ≤ 20 ms paraît tenable,
  la cible de 200 req/s en séquentiel est incertaine.
- **Conclusion :** le service est déployable en Edge sans changer de modèle,
  mais seule une campagne `run_campaign` sur le Pi trancherait. Il faudrait
  aussi construire une image Docker arm64, ce qui n'a pas été testé.

### Cloud CPU (estimé)

Une petite VM ARM de 2 vCPU et 2 Gio, comme l'AWS EC2 `t4g.small`, coûte
environ 0,02 $/h à la demande en région Paris, soit environ 15 $/mois
(prix relevés le 17/12/2026 sur des agrégateurs tiers, par exemple
[ec2db](https://ec2db.pages.dev/instances/t4g.small) ; à vérifier sur la
[page officielle AWS](https://aws.amazon.com/ec2/pricing/on-demand/)). Deux
workers y tiendraient en mémoire. Pour un service aussi léger, le coût est
celui de la VM allumée en permanence, pas celui de l'inférence. Une option
serverless facturée à la requête serait aussi envisageable, mais le
démarrage à froid (chargement de Python et de scikit-learn) dépasserait
largement la cible de 20 ms : non mesuré ici.

### GPU : sans intérêt pour ce modèle

Un GPU accélère de gros produits matriciels denses. Ici, il y a 8
multiplications-additions par match, et l'entrée est catégorielle. Copier un
batch vers le GPU, lancer un noyau et rapatrier le résultat coûterait au
moins des dizaines de microsecondes, pour un calcul utile de quelques
nanosecondes. Surtout, le temps mesuré est dominé par le Python de
scikit-learn et par l'overhead HTTP, que le GPU ne réduit pas. Aucun GPU ni
CUDA n'est utilisé, et nous n'en recommandons pas.

### FPGA : sans intérêt ici

Un FPGA se justifie pour un calcul lourd et régulier avec une contrainte de
latence ou d'énergie très forte, à volume élevé. Notre calcul tient en
quelques additions, et 50 à 85 % de la latence vient du service HTTP autour
du modèle (mesuré). Un FPGA n'apporterait rien de mesurable, pour un coût de
développement élevé.

### Où se trouvent les vrais gains

Les leviers mesurés ou mesurables sont logiciels :

1. **le batching** : ×15 à ×17 en matchs prédits par seconde (mesuré) ;
2. **plusieurs workers** : sur l'Intel, +0 à +43 % de débit pour ×2 à ×4
   de mémoire, car le goulot y est l'attente côté transport (mesuré) ; à
   remesurer sur l'Apple M5, où un worker sature son cœur ;
3. **supprimer le coût fixe de scikit-learn** : encoder directement les 8
   indices actifs et sommer leurs poids ramènerait l'inférence de l'ordre de
   la milliseconde à quelques microsecondes (estimé), sans changer les
   prédictions ;
4. **un client à connexions persistantes** (keep-alive), pour réduire
   l'overhead de transport (non mesuré).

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
  publié par `/model/info`, ou de tout l'arbre de processus avec
  `--server-tree-pid` (plusieurs workers). Chaque réponse porte l'en-tête
  `x-server-time-ms`, qui permet de décomposer l'overhead du service.
- dérive et journal : `/metrics` expose aussi le taux de catégories
  inconnues du one-hot (`unknown_category_rate`) ; `BRAWL_REQUEST_LOG`
  active un journal CSV par requête. `scripts/drift_smoke.py` vérifie que
  l'alerte reste muette sur le trafic nominal et se déclenche sur une dérive
  simulée.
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
