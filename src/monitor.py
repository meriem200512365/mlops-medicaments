"""Surveillance de dérive Evidently et règle simple de ré-entraînement."""
import json
import logging
import sys
import numpy as np
import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset
from src.config import PROCESSED, REPORTS, TARGET, load_params
from sklearn.metrics import f1_score
from src.register import register

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

def drift_report(reference: pd.DataFrame, current: pd.DataFrame, output: str, threshold: float) -> float:
    """Génère le rapport HTML et renvoie la part des colonnes en dérive."""
    columns = [c for c in reference.columns if c != TARGET]
    report = Report(metrics=[DataDriftPreset(columns=columns, drift_share=threshold)])
    report.run(reference_data=reference[columns], current_data=current[columns])
    REPORTS.mkdir(parents=True, exist_ok=True)
    report.save_html(str(REPORTS / output))
    result = report.as_dict()
    metrics = result.get("metrics", [])
    share = 0.0
    for item in metrics:
        payload = item.get("result", {})
        if "share_of_drifted_columns" in payload:
            share = float(payload["share_of_drifted_columns"]); break
        if "number_of_drifted_columns" in payload and "number_of_columns" in payload:
            share = float(payload["number_of_drifted_columns"]) / max(1, int(payload["number_of_columns"]))
    return share

def monitor() -> bool:
    """Compare référence/test, simule une dérive, et retourne si un réentraînement est requis."""
    params = load_params()
    reference = pd.read_csv(PROCESSED / "train.csv")
    current = pd.read_csv(PROCESSED / "test.csv")
    observed_share = drift_report(reference, current, "derive_reference_vs_test.html", params["drift_share_threshold"])
    simulated = current.copy()
    rng = np.random.default_rng(params["seed"])
    for col in ["PPV", "PH", "PRIX_BR"]:
        simulated[col] = simulated[col] * 1.3 * rng.normal(1.0, 0.03, size=len(simulated))
    if "FORME" in simulated and len(simulated) > 20:
        forms = simulated["FORME"].value_counts().head(3).index
        simulated = simulated[simulated["FORME"].isin(forms)].copy()
        if len(simulated) < 10: simulated = current.copy()
    simulated_share = drift_report(reference, simulated, "derive_simulee.html", params["drift_share_threshold"])
    # Score courant uniquement si une exportation locale du modèle existe.
    try:
        import joblib
        model = joblib.load("model/model.joblib")
        predictions = model.predict(current.drop(columns=[TARGET]))
        current_f1 = float(f1_score(current[TARGET], predictions, average="macro"))
    except FileNotFoundError:
        logging.warning("Modèle local absent: la règle F1 est indisponible avant register.")
        current_f1 = 1.0
    # La décision se fonde sur le jeu courant observé; la dérive synthétique sert de démonstration.
    retrain = observed_share > params["drift_share_threshold"] or current_f1 < params["f1_threshold"]
    summary = {"derive_observee_part": observed_share, "derive_simulee_part": simulated_share, "f1_courant": current_f1, "retrain_needed": retrain}
    (REPORTS / "monitoring.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("RETRAIN NEEDED" if retrain else "No retraining required")
    return retrain

if __name__ == "__main__":
    sys.exit(1 if monitor() else 0)
