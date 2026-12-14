"""API FastAPI pour prédire la catégorie princeps/générique."""
from datetime import datetime, timezone
import csv
import logging
from pathlib import Path
from typing import Any
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict
from src.config import MODEL_DIR, REPORTS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
app = FastAPI(title="Classification de médicaments", description="Contrôle qualité d'un référentiel; sans usage médical.", version="1.0.0")
MODEL_PATH = MODEL_DIR / "model.joblib"
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None

class Medicament(BaseModel):
    """Caractéristiques attendues par le modèle."""
    model_config = ConfigDict(extra="forbid")
    nom: str | None = None
    dci1: str | None = None
    dosage1: float | None = None
    unite_dosage1: str | None = None
    forme: str | None = None
    presentation: str | None = None
    ppv: float | None = None
    ph: float | None = None
    prix_br: float | None = None
    taux_remboursement: float | None = None

class Batch(BaseModel):
    medicaments: list[Medicament] = Field(min_length=1, max_length=500)

def to_frame(item: Medicament) -> pd.DataFrame:
    """Convertit l'entrée API en schéma pandas du modèle."""
    data = item.model_dump()
    return pd.DataFrame([{ "NOM": data["nom"], "DCI1": data["dci1"], "DOSAGE1": data["dosage1"], "UNITE_DOSAGE1": data["unite_dosage1"],
        "FORME": data["forme"], "PRESENTATION": data["presentation"], "PPV": data["ppv"], "PH": data["ph"], "PRIX_BR": data["prix_br"], "TAUX_REMBOURSEMENT": data["taux_remboursement"] }])

def predict_one(item: Medicament) -> dict[str, Any]:
    if model is None: raise HTTPException(status_code=503, detail="Modèle indisponible. Exécutez make train puis make register.")
    try:
        frame = to_frame(item); prediction = str(model.predict(frame)[0])
        if hasattr(model, "predict_proba"): confidence = float(max(model.predict_proba(frame)[0]))
        elif hasattr(model[-1], "predict_proba"): confidence = float(max(model.predict_proba(frame)[0]))
        else: confidence = 0.0
        result = {"type": prediction, "libelle": "princeps" if prediction == "P" else "générique", "confiance": confidence}
        log_prediction(item, result)
        return result
    except HTTPException: raise
    except Exception as exc:
        logging.exception("Échec de prédiction")
        raise HTTPException(status_code=422, detail=f"Entrée incompatible avec le modèle: {exc}") from exc

def log_prediction(item: Medicament, result: dict) -> None:
    """Ajoute l'entrée et la sortie au CSV de suivi local."""
    REPORTS.mkdir(parents=True, exist_ok=True); path = REPORTS / "predictions_log.csv"
    new_file = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["timestamp_utc", *Medicament.model_fields.keys(), "type", "confiance"])
        if new_file: writer.writeheader()
        writer.writerow({"timestamp_utc": datetime.now(timezone.utc).isoformat(), **item.model_dump(), "type": result["type"], "confiance": result["confiance"]})

@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok" if model is not None else "model_missing"}

@app.post("/predict")
def predict(item: Medicament) -> dict[str, Any]: return predict_one(item)

@app.post("/predict_batch")
def predict_batch(batch: Batch) -> dict[str, list[dict[str, Any]]]:
    return {"predictions": [predict_one(item) for item in batch.medicaments]}
