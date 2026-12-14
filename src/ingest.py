"""Chargement, normalisation et contrôle des données sources."""
import json
import logging
import re
import unicodedata
import pandas as pd
from src.config import RAW_FILE, PROCESSED, REPORTS, FEATURE_COLUMNS, TARGET

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

def normalize_text(value: object) -> object:
    """Met en majuscules, retire les accents et normalise les espaces."""
    if pd.isna(value):
        return value
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", text).strip().upper()

def ingest(source: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Lit le classeur, vérifie ses colonnes et écrit CSV et rapport qualité."""
    path = source or str(RAW_FILE)
    raw = pd.read_excel(path, sheet_name=0, engine="openpyxl")
    raw.columns = [normalize_text(c) for c in raw.columns]
    # Les espaces et accents sont harmonisés pour accepter les en-têtes réels du fichier.
    raw.columns = [str(c).replace(" ", "_").replace(".", "") for c in raw.columns]
    aliases = {"PRINCEPS_GENERIQUE": ["PRINCEPS_GENERIQUE", "PRINCEPS/GENERIQUE"],
               "TAUX_REMBOURSEMENT": ["TAUX_REMBOURSEMENT"]}
    for canonical, variants in aliases.items():
        found = next((v for v in variants if v in raw.columns), None)
        if found and found != canonical:
            raw = raw.rename(columns={found: canonical})
    required = {"CODE", *FEATURE_COLUMNS, TARGET}
    missing_cols = sorted(required.difference(raw.columns))
    if missing_cols:
        raise ValueError(f"Colonnes requises absentes: {missing_cols}. Reçues: {list(raw.columns)}")
    if raw["CODE"].duplicated().any():
        raise ValueError("La colonne CODE contient des identifiants dupliqués.")
    # Compter les doublons sur les valeurs sources, avant normalisation des libellés.
    raw_dupe_count = int(raw.duplicated(subset=[c for c in raw.columns if c != "CODE"], keep="first").sum())
    df = raw.copy()
    for col in ["NOM", "PRESENTATION", "FORME", "DCI1", "UNITE_DOSAGE1", TARGET]:
        df[col] = df[col].map(normalize_text)
    df["DOSAGE1_TEXTE"] = df["DOSAGE1"].astype("string")
    df["DOSAGE1"] = pd.to_numeric(df["DOSAGE1_TEXTE"], errors="coerce")
    df["TAUX_REMBOURSEMENT"] = pd.to_numeric(
        df["TAUX_REMBOURSEMENT"].astype("string").str.replace("%", "", regex=False).str.replace(",", ".", regex=False), errors="coerce")
    for col in ["PPV", "PH", "PRIX_BR"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    invalid_target = sorted(set(df[TARGET].dropna()) - {"P", "G"})
    if invalid_target:
        raise ValueError(f"Valeurs de cible non prises en charge: {invalid_target}")
    # Rapport calculé avant la suppression de l'identifiant.
    report = {
        "lignes": int(len(df)), "colonnes": int(len(raw)),
        "valeurs_manquantes": {k: int(v) for k, v in df.isna().sum().items() if v},
        "prix_nuls": {c: int(df[c].eq(0).sum()) for c in ["PPV", "PH", "PRIX_BR"]},
        "doublons_hors_code": raw_dupe_count,
        "repartition_cible": {str(k): int(v) for k, v in df[TARGET].value_counts(dropna=False).items()},
        "codes_uniques": bool(df["CODE"].is_unique),
    }
    model_data = df.drop(columns="CODE")
    PROCESSED.mkdir(parents=True, exist_ok=True); REPORTS.mkdir(parents=True, exist_ok=True)
    model_data.to_csv(PROCESSED / "medicaments.csv", index=False)
    (REPORTS / "qualite_donnees.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logging.info("Ingestion terminée: %s lignes", len(model_data))
    return model_data, report

if __name__ == "__main__":
    ingest()
