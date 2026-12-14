"""Enregistre le gagnant dans MLflow et l'exporte pour le conteneur autonome."""
import json
import logging
import shutil
from datetime import datetime, timezone
import mlflow
import mlflow.sklearn
import pandas as pd
from src.config import PROCESSED, MODEL_DIR, TARGET, FEATURE_COLUMNS, load_params

def register() -> dict:
    """Sélectionne le run de comparaison au meilleur F1 macro et définit l'alias production."""
    params = load_params(); mlflow.set_experiment(params["mlflow_experiment"])
    runs = mlflow.search_runs(order_by=["metrics.f1_macro DESC"], max_results=100)
    if not runs.empty:
        runs = runs[runs["tags.type"].isin(["comparaison", "ablation"])]
    if runs.empty: raise RuntimeError("Aucun run d'entraînement trouvé; lancer train.py d'abord.")
    row = runs.iloc[0]; run_id = row["run_id"]
    model_uri = f"runs:/{run_id}/model"
    model = mlflow.sklearn.load_model(model_uri)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    import joblib
    joblib.dump(model, MODEL_DIR / "model.joblib", compress=3)
    metadata = {"run_id": run_id, "f1_macro": float(row["metrics.f1_macro"]), "date_utc": datetime.now(timezone.utc).isoformat(), "model": row.get("tags.modele", "unknown"), "type": row.get("tags.type", "unknown"), "features_desactivees": row.get("tags.features_desactivees", "")}
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    client = mlflow.MlflowClient()
    name = params["model_registry_name"]
    try: client.get_registered_model(name)
    except Exception: client.create_registered_model(name)
    version = client.create_model_version(name=name, source=model_uri, run_id=run_id)
    client.set_registered_model_alias(name, "production", version.version)
    return metadata

if __name__ == "__main__": print(register())
