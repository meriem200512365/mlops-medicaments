# MLOps médicaments : Princeps ou générique

Projet pédagogique de contrôle qualité d'un référentiel. Le classificateur prédit l'étiquette historique **P/G**; il ne constitue pas un outil médical.

## Données et source

Le fichier `data/raw/ref-des-medicaments-cnops-2014.xlsx` provient du référentiel CNOPS publié sur [data.gov.ma](https://www.data.gov.ma/). Licence indiquée par la source : ODbL. Il contient 5 917 lignes et 12 colonnes. L'identifiant `CODE` est validé puis exclu des entrées du modèle. L'ingestion conserve aussi le dosage original dans `DOSAGE1_TEXTE`, tout en transformant `DOSAGE1` en numérique avec coercition.

## Pipeline

```text
XLSX -> ingestion/qualité -> CSV nettoyé -> split groupé -> pipelines sklearn
                                                     -> MLflow -> modèle local
                                                     -> Evidently -> rapports HTML
modèle local -> FastAPI / Docker
```

Le split rassemble `NOM + DCI1` pour empêcher qu'un même groupe apparaisse dans train et test. Le preprocessing TF-IDF, les imputations et l'encodage catégoriel sont ajustés dans le pipeline sklearn. Les transformations de données ne sont donc pas apprises sur le test.

## Installation

Python 3.11 est la version cible. Depuis la racine du dépôt, dans PowerShell :

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

La liste versionnée se trouve dans `requirements.txt` (une dépendance par ligne). Pour DVC, le remote de démonstration est le dossier local `../dvc-remote` à côté du dépôt. Dans `.dvc/config`, le chemin est `../../dvc-remote`, relatif au dossier `.dvc`.

Le dépôt inclut le classeur source et le modèle exporté afin que les tests CI et l'image Docker fonctionnent après un clone. Le remote DVC est local à la machine et n'est pas hébergé sur GitHub; `dvc repro` reconstruit les sorties à partir du classeur présent dans le dépôt.

## Exécution de bout en bout

```powershell
python -m src.ingest
python -m src.split
python -m src.train
python -m src.register
python -m src.monitor
```

Ou utilisez `make all` dans un shell disposant de GNU Make. Les commandes ciblées sont `make ingest`, `make split`, `make train`, `make register`, `make monitor`, `make retrain`, `make test`, `make serve`, `make docker-build` et `make docker-run`.

Pour DVC, initialisez une fois le dépôt et le cache local, puis exécutez :

```powershell
dvc add data/raw/ref-des-medicaments-cnops-2014.xlsx
dvc repro
```

Les données brutes sont suivies par DVC; les intermédiaires et le modèle sont des sorties de pipeline DVC. DVC conserve le cache dans `.dvc/cache` et le remote de démo à côté du dépôt.

## MLflow

Les runs sont suivis dans `mlruns/` localement. Pour ouvrir l'interface après l'entraînement :

```powershell
python -m mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000
```

Puis visitez [http://127.0.0.1:5000](http://127.0.0.1:5000). Le gagnant est exporté dans `model/` et enregistré dans le registre avec l'alias `production`.

## Application Streamlit

L'interface de classification se lance indépendamment de l'API FastAPI :

```powershell
python -m streamlit run app/streamlit_app.py
```

Streamlit affiche le formulaire sur [http://localhost:8501](http://localhost:8501). L'interface utilise le même modèle exporté que l'API et consigne les prédictions dans `data/reports/predictions_log.csv`.

## API

```powershell
python -m uvicorn app.main:app
```

Le serveur démarre sans rechargement automatique. Cela évite que WatchFiles surveille `.venv/` dans ce dossier OneDrive et interrompe le processus à chaque changement de fichier.

Ouvrez [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs). Exemple :

```powershell
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"nom":"EXEMPLE","dci1":"SUBSTANCE","dosage1":10,"unite_dosage1":"MG","forme":"COMPRIME","presentation":"BOITE","ppv":10,"ph":8,"prix_br":6,"taux_remboursement":70}'
```

`GET /health`, `POST /predict` et `POST /predict_batch` sont disponibles. Les entrées/sorties sont ajoutées à `data/reports/predictions_log.csv`.

## Docker et CI

Le build local : `docker build -t mlops-medicaments:local .`, puis `docker run --rm -p 8000:8000 mlops-medicaments:local`. Il nécessite un modèle produit au préalable (`python -m src.train` puis `python -m src.register`). L'image embarque `model/`, sans dépendance à un serveur MLflow. GitHub Actions exécute pytest et le build Docker; sur `main`, publie l'image sur GHCR avec `GITHUB_TOKEN`.

## Résultats

Exécution réelle sur 4 745 lignes d'entraînement et 1 172 lignes de test, séparées par groupe `NOM + DCI1` :

| Expérience | F1 macro | Précision macro | Rappel macro | Accuracy |
|---|---:|---:|---:|---:|
| Logistique | 0,7773 | 0,7781 | 0,7777 | 0,7773 |
| LinearSVC calibré | 0,7833 | 0,7833 | 0,7834 | 0,7833 |
| Random Forest | 0,7442 | 0,7459 | 0,7442 | 0,7449 |
| Gradient Boosting | 0,6982 | 0,7017 | 0,6987 | 0,6997 |
| Ablation sans NOM | 0,6860 | 0,6862 | 0,6862 | 0,6860 |
| Ablation sans PPV/PH/PRIX_BR | 0,7730 | 0,7733 | 0,7733 | 0,7730 |
| Ablation sans remboursement | 0,7841 | 0,7843 | 0,7843 | 0,7841 |
| Ablation sans DCI1 | **0,7976** | 0,7979 | 0,7976 | 0,7978 |

Le modèle exporté est le meilleur run mesuré, `LinearSVC` sans DCI1. Les résultats sont aussi écrits dans [`data/reports/resultats.md`](data/reports/resultats.md) et `data/reports/metrics.json` lors de l'entraînement.

Les zéros de prix observés sont rapportés dans `data/reports/qualite_donnees.json`; aucune valeur métier n'est inventée. Les médianes d'imputation sont apprises dans le pipeline.

## Monitoring et limites

`python -m src.monitor` compare `train.csv` à `test.csv` et génère `derive_reference_vs_test.html`. Il produit aussi `derive_simulee.html` en multipliant les prix par 1,3 avec du bruit et en filtrant certaines formes. Cette dérive est **simulée faute de données de production**. Le script affiche `RETRAIN NEEDED` et retourne un code non nul si la part des colonnes dérivées dépasse `drift_share_threshold` ou si le F1 courant passe sous `f1_threshold`. `make retrain` relance entraînement et export.

Limites : le référentiel date de 2014; le nom et les prix/remboursements peuvent révéler indirectement la cible (les ablations sont à comparer); les doublons métier sont gérés par un split groupé, qui peut modifier la proportion exacte du test; les scores ne garantissent pas les performances sur un référentiel actuel. Aucun usage médical n'est visé.
