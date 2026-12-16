"""Interface Streamlit pour classifier un médicament en princeps/générique."""
from __future__ import annotations

import streamlit as st
from fastapi import HTTPException
from pydantic import ValidationError

from app.main import Medicament, predict_one

st.set_page_config(
    page_title="Classification de médicaments",
    page_icon="💊",
    layout="centered",
)

st.title("💊 Classification de médicaments")
st.caption("Outil pédagogique de contrôle qualité d’un référentiel — sans usage médical.")
st.write(
    "Renseignez les informations disponibles. Les champs laissés vides seront "
    "traités par le pipeline du modèle."
)

with st.form("medicament_form"):
    st.subheader("Informations du médicament")
    nom = st.text_input("Nom commercial")
    dci1 = st.text_input("DCI (substance active)")
    col1, col2 = st.columns(2)
    with col1:
        dosage1 = st.number_input("Dosage", min_value=0.0, value=0.0, step=0.1)
        unite_dosage1 = st.text_input("Unité du dosage", placeholder="MG, ML…")
        forme = st.text_input("Forme", placeholder="COMPRIME, SIROP…")
    with col2:
        presentation = st.text_input("Présentation", placeholder="BOITE…")
        ppv = st.number_input("PPV", min_value=0.0, value=0.0, step=0.1)
        ph = st.number_input("PH", min_value=0.0, value=0.0, step=0.1)
    col3, col4 = st.columns(2)
    with col3:
        prix_br = st.number_input("Prix BR", min_value=0.0, value=0.0, step=0.1)
    with col4:
        taux_remboursement = st.number_input(
            "Taux de remboursement (%)", min_value=0.0, max_value=100.0,
            value=0.0, step=1.0,
        )
    submitted = st.form_submit_button("Classifier", type="primary", use_container_width=True)

if submitted:
    try:
        medicament = Medicament(
            nom=nom.strip() or None,
            dci1=dci1.strip() or None,
            dosage1=dosage1 or None,
            unite_dosage1=unite_dosage1.strip() or None,
            forme=forme.strip() or None,
            presentation=presentation.strip() or None,
            ppv=ppv or None,
            ph=ph or None,
            prix_br=prix_br or None,
            taux_remboursement=taux_remboursement or None,
        )
        result = predict_one(medicament)
        label = "Princeps" if result["type"] == "P" else "Générique"
        st.success(f"Classe prédite : **{label}** ({result['type']})")
        if result["confiance"] > 0:
            st.metric("Confiance estimée", f"{result['confiance']:.1%}")
        else:
            st.info("Le modèle ne fournit pas de score de confiance exploitable.")
        st.caption("Cette prédiction est une estimation du modèle, pas un avis médical.")
    except (HTTPException, ValidationError, ValueError) as exc:
        detail = getattr(exc, "detail", str(exc))
        st.error(f"Prédiction impossible : {detail}")

with st.expander("À propos de la prédiction"):
    st.markdown(
        "- **P** : princeps selon l’étiquette historique du jeu de données.\n"
        "- **G** : générique selon cette même étiquette.\n"
        "- Les informations manquantes peuvent être imputées par le pipeline.\n"
        "- Le référentiel utilisé date de 2014; les résultats peuvent ne pas refléter le marché actuel."
    )
