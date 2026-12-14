"""Entraînement comparatif, ablations et suivi MLflow."""
import json
import logging
import tempfile
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score, ConfusionMatrixDisplay
from src.config import PROCESSED, REPORTS, TARGET, FEATURE_COLUMNS, load_params
from src.features import build_preprocessor

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
MODELS = {
    "LogisticRegression": LogisticRegression(max_iter=1200, class_weight="balanced", random_state=42),
    "LinearSVC": CalibratedClassifierCV(LinearSVC(class_weight="balanced", random_state=42), cv=3),
    "RandomForest": RandomForestClassifier(n_estimators=250, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=42),
    "GradientBoosting": GradientBoostingClassifier(n_estimators=120, random_state=42),
}

def run_one(name: str, estimator, train: pd.DataFrame, test: pd.DataFrame, disabled: list[str] | None, kind: str) -> dict:
    """Ajuste un pipeline, enregistre métriques et artefacts."""
    cols = [c for c in FEATURE_COLUMNS if c not in (disabled or [])]
    X_train, y_train = train[cols], train[TARGET]
    X_test, y_test = test[cols], test[TARGET]
    steps = [("preprocessor", build_preprocessor(disabled))]
    # GradientBoostingClassifier n'accepte pas de matrice creuse: réduire en dense sans exploser la mémoire.
    if name.startswith("GradientBoosting"):
        steps.append(("reduction", TruncatedSVD(n_components=100, random_state=42)))
    steps.append(("classifier", estimator))
    pipeline = Pipeline(steps)
    with mlflow.start_run(run_name=f"{kind}-{name}"):
        mlflow.set_tags({"type": kind, "modele": name, "features_desactivees": ",".join(disabled or [])})
        mlflow.log_params({"modele": name, "seed": load_params()["seed"], "features_desactivees": ",".join(disabled or [])})
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        metrics = {"f1_macro": f1_score(y_test, pred, average="macro"), "precision": precision_score(y_test, pred, average="macro", zero_division=0),
                   "rappel": recall_score(y_test, pred, average="macro", zero_division=0), "accuracy": accuracy_score(y_test, pred)}
        mlflow.log_metrics(metrics)
        fig, ax = plt.subplots(figsize=(5, 4)); ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=ax); fig.tight_layout()
        with tempfile.TemporaryDirectory() as temp:
            image_path = Path(temp) / "matrice_confusion.png"; fig.savefig(image_path); plt.close(fig)
            mlflow.log_artifact(str(image_path))
        try:
            from mlflow.models import infer_signature
            sample = X_train.head(3)
            mlflow.sklearn.log_model(pipeline, artifact_path="model", signature=infer_signature(sample, pipeline.predict(sample)), input_example=sample)
        except Exception as exc:
            logging.warning("Journalisation du modèle MLflow impossible: %s", exc)
        return {"modele": name, "type": kind, **metrics, "disabled": disabled or [], "pipeline": pipeline}

def train() -> list[dict]:
    """Compare quatre modèles, puis les ablations du meilleur algorithme."""
    params = load_params(); mlflow.set_experiment(params["mlflow_experiment"])
    train_df = pd.read_csv(PROCESSED / "train.csv"); test_df = pd.read_csv(PROCESSED / "test.csv")
    comparison = [run_one(n, m, train_df, test_df, None, "comparaison") for n, m in MODELS.items()]
    winner = max(comparison, key=lambda x: x["f1_macro"])
    ablations = []
    groups = {"sans_NOM": ["NOM"], "sans_prix": ["PPV", "PH", "PRIX_BR"], "sans_remboursement": ["TAUX_REMBOURSEMENT"], "sans_DCI1": ["DCI1"]}
    estimator = MODELS[winner["modele"]]
    for label, disabled in groups.items():
        result = run_one(f"{winner['modele']}_{label}", estimator, train_df, test_df, disabled, "ablation")
        result["modele"] = label; ablations.append(result)
    all_results = comparison + ablations
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "metrics.json").write_text(json.dumps([{k:v for k,v in x.items() if k != "pipeline"} for x in all_results], indent=2), encoding="utf-8")
    lines = ["# Résultats d’entraînement", "", f"Meilleur modèle: **{winner['modele']}** (F1 macro {winner['f1_macro']:.4f}).", "", "| Expérience | F1 macro | Précision macro | Rappel macro | Accuracy |", "|---|---:|---:|---:|---:|"]
    for x in all_results: lines.append(f"| {x['type']} · {x['modele']} | {x['f1_macro']:.4f} | {x['precision']:.4f} | {x['rappel']:.4f} | {x['accuracy']:.4f} |")
    lines += ["", "Les résultats sont évalués sur un split groupé NOM + DCI1. Les performances peuvent rester optimistes si le nom ou certains prix/remboursements codent indirectement l’étiquette; comparer les ablations avant toute interprétation."]
    (REPORTS / "resultats.md").write_text("\n".join(lines), encoding="utf-8")
    return all_results

if __name__ == "__main__": train()
