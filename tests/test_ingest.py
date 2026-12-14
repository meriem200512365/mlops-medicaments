"""Contrôles de l'étape ingestion."""
import pandas as pd
import src.ingest as ingest_module
from src.config import FEATURE_COLUMNS, TARGET

def test_ingest_schema_and_code_unique(tmp_path):
    ingest_module.PROCESSED = tmp_path / "processed"
    ingest_module.REPORTS = tmp_path / "reports"
    source = tmp_path / "source.xlsx"
    pd.DataFrame({
        "CODE": ["A", "B"], "NOM": ["alpha", "bêta"], "DCI1": ["substance a", "substance b"],
        "DOSAGE1": ["10", "300 / 5"], "UNITE_DOSAGE1": ["mg", "mg"], "FORME": ["comprimé", "sirop"],
        "PRESENTATION": ["boîte", "flacon"], "PPV": [10, 0], "PH": [8, 0], "PRIX_BR": [6, 0],
        "PRINCEPS_GENERIQUE": ["P", "G"], "TAUX_REMBOURSEMENT": ["70%", "0%"],
    }).to_excel(source, index=False)
    data, report = ingest_module.ingest(str(source))
    assert "CODE" not in data.columns
    assert set(FEATURE_COLUMNS + [TARGET]).issubset(data.columns)
    assert report["codes_uniques"] is True
