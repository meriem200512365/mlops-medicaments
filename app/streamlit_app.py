"""Interface Streamlit pour classifier un médicament en princeps/générique."""
from __future__ import annotations

import json

import streamlit as st
from fastapi import HTTPException
from pydantic import ValidationError

from app.main import Medicament, model, predict_one
from src.config import MODEL_DIR

try:
    MODEL_METADATA = json.loads((MODEL_DIR / "metadata.json").read_text(encoding="utf-8"))
except (OSError, json.JSONDecodeError):
    MODEL_METADATA = {}
DISABLED_FEATURES = {
    value.strip()
    for value in MODEL_METADATA.get("features_desactivees", "").split(",")
    if value.strip()
}

st.set_page_config(
    page_title="Classif Médicaments",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {max-width: 1120px; padding-top: 2.2rem; padding-bottom: 3rem;}
      [data-testid="stAppViewContainer"] {background: #f5f7fb;}
      [data-testid="stSidebar"] {background: #eef2f8;}
      .hero {padding: 1.7rem 2rem; border-radius: 20px; color: white;
        background: linear-gradient(115deg, #123b62 0%, #176b73 100%); margin-bottom: 1.4rem;}
      .hero h1 {color: white; margin: 0 0 .45rem 0; font-size: 2rem;}
      .hero p {color: #e2f1f2; margin: 0; font-size: 1rem;}
      div[data-testid="stForm"] {background: white; border: 1px solid #e2e8f0;
        border-radius: 16px; padding: 1.35rem 1.5rem;}
      div.stButton > button, div[data-testid="stFormSubmitButton"] > button {
        border-radius: 10px; min-height: 2.8rem; font-weight: 650;}
      .small-note {color: #526174; font-size: .92rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>💊 Classif Médicaments</h1>
      <p>Estimation de l’étiquette historique princeps ou générique à partir des caractéristiques saisies.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("À propos")
    st.write("Application pédagogique de classification d’un référentiel de médicaments.")
    st.divider()
    if model is None:
        st.error("Modèle introuvable. Exécute l’entraînement et l’enregistrement.")
    else:
        st.success("Modèle chargé et prêt.")
        if MODEL_METADATA:
            st.caption(
                f"Modèle : {MODEL_METADATA.get('model', 'inconnu')} · "
                f"F1 macro : {MODEL_METADATA.get('f1_macro', 0):.3f}"
            )
            if DISABLED_FEATURES:
                st.info("Variables ignorées par ce modèle : " + ", ".join(sorted(DISABLED_FEATURES)))
    st.caption(
        "Entraîné sur un référentiel de 2014. Cette estimation ne constitue "
        "ni un avis médical ni une recommandation de traitement."
    )
    st.markdown("[Documentation API](http://127.0.0.1:8000/docs)")

st.markdown("### Décrire le médicament")
st.markdown(
    '<p class="small-note">Les champs sont facultatifs. Active un champ numérique seulement si tu connais sa valeur; zéro reste une valeur valide.</p>',
    unsafe_allow_html=True,
)

with st.form("medicament_form", clear_on_submit=False):
    st.markdown("#### Identité")
    c1, c2 = st.columns(2)
    with c1:
        nom = st.text_input("Nom commercial", placeholder="Ex. nom figurant sur la boîte")
        dci1 = (
            None
            if "DCI1" in DISABLED_FEATURES
            else st.text_input("DCI / substance active", placeholder="Ex. substance active")
        )
    with c2:
        forme = st.text_input("Forme pharmaceutique", placeholder="Ex. COMPRIME, SIROP")
        presentation = st.text_input("Présentation", placeholder="Ex. boîte de 20")

    st.markdown("#### Dosage")
    c3, c4 = st.columns(2)
    with c3:
        dosage_present = st.checkbox("Je connais le dosage")
        dosage1 = (
            st.number_input("Dosage", min_value=0.0, value=0.0, step=0.1, format="%.2f")
            if dosage_present else None
        )
    with c4:
        unite_dosage1 = st.text_input("Unité du dosage", placeholder="MG, ML…")

    st.markdown("#### Prix et remboursement")
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        ppv_present = st.checkbox("Saisir le PPV")
        ppv = st.number_input("PPV", min_value=0.0, value=0.0, step=0.1, format="%.2f") if ppv_present else None
    with p2:
        ph_present = st.checkbox("Saisir le PH")
        ph = st.number_input("PH", min_value=0.0, value=0.0, step=0.1, format="%.2f") if ph_present else None
    with p3:
        prix_br_present = st.checkbox("Saisir le prix BR")
        prix_br = st.number_input("Prix BR", min_value=0.0, value=0.0, step=0.1, format="%.2f") if prix_br_present else None
    with p4:
        remboursement_present = st.checkbox("Saisir le taux")
        taux_remboursement = (
            st.number_input(
                "Remboursement (%)", min_value=0.0, max_value=100.0,
                value=0.0, step=1.0, format="%.1f",
            )
            if remboursement_present else None
        )

    submitted = st.form_submit_button(
        "✨ Lancer la classification",
        type="primary",
        use_container_width=True,
    )

if submitted:
    if model is None:
        st.error("Le fichier du modèle est absent. Lance d’abord : python -m src.train puis python -m src.register.")
    else:
        try:
            medicament = Medicament(
                nom=nom.strip() or None,
                dci1=(dci1.strip() or None) if isinstance(dci1, str) else None,
                dosage1=dosage1,
                unite_dosage1=unite_dosage1.strip() or None,
                forme=forme.strip() or None,
                presentation=presentation.strip() or None,
                ppv=ppv,
                ph=ph,
                prix_br=prix_br,
                taux_remboursement=taux_remboursement,
            )
            result = predict_one(medicament)
            if result["type"] == "P":
                st.success("### Résultat : Princeps (P)")
            else:
                st.info("### Résultat : Générique (G)")

            score_col, label_col = st.columns([1, 2])
            with score_col:
                if result["confiance"] > 0:
                    st.metric("Confiance estimée", f"{result['confiance']:.1%}")
                else:
                    st.metric("Confiance estimée", "Non disponible")
            with label_col:
                st.markdown("**Comment lire ce résultat ?**")
                st.write(
                    "Il s’agit de la classe choisie par le modèle à partir des champs fournis. "
                    "Une confiance élevée ne garantit pas que l’étiquette soit exacte."
                )
            with st.expander("Voir le résumé des informations saisies"):
                st.json({
                    "Nom": nom or "Non renseigné",
                    "DCI": (dci1 or "Non renseignée") if isinstance(dci1, str) else "Non utilisée par ce modèle",
                    "Dosage": f"{dosage1:g} {unite_dosage1}".strip() if dosage1 is not None else "Non renseigné",
                    "Forme": forme or "Non renseignée",
                    "Présentation": presentation or "Non renseignée",
                    "PPV": ppv,
                    "PH": ph,
                    "Prix BR": prix_br,
                    "Remboursement (%)": taux_remboursement,
                })
            st.caption(
                "Classification automatique à visée pédagogique. Le référentiel date de 2014; "
                "ce résultat ne doit pas guider une décision de santé."
            )
        except (HTTPException, ValidationError, ValueError) as exc:
            detail = getattr(exc, "detail", str(exc))
            st.error(f"Classification impossible : {detail}")

with st.expander("Comprendre les classes et les limites"):
    st.markdown(
        """
        - **P — Princeps** et **G — Générique** reprennent les étiquettes du jeu de données historique.
        - Le modèle peut imputer certaines informations manquantes pendant la prédiction.
        - Le score de confiance est une estimation du modèle, pas une probabilité de vérité garantie.
        - Les médicaments ou prix actuels peuvent différer du référentiel d’entraînement (2014).
        """
    )
