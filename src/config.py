"""Configuration et schéma communs du projet."""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data/raw/ref-des-medicaments-cnops-2014.xlsx"
PROCESSED = ROOT / "data/processed"
REPORTS = ROOT / "data/reports"
MODEL_DIR = ROOT / "model"
TARGET = "PRINCEPS_GENERIQUE"
TEXT_COLUMNS = ["NOM", "PRESENTATION", "FORME", "DCI1"]
NUMERIC_COLUMNS = ["PPV", "PH", "PRIX_BR", "DOSAGE1", "TAUX_REMBOURSEMENT"]
CATEGORICAL_COLUMNS = ["UNITE_DOSAGE1"]
FEATURE_COLUMNS = TEXT_COLUMNS + NUMERIC_COLUMNS + CATEGORICAL_COLUMNS

def load_params() -> dict:
    """Charge la configuration centralisée."""
    with (ROOT / "params.yaml").open(encoding="utf-8") as f:
        return yaml.safe_load(f)
