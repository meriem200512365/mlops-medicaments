# Résultats d’entraînement

Meilleur modèle: **LinearSVC** (F1 macro 0.7833).

| Expérience | F1 macro | Précision macro | Rappel macro | Accuracy |
|---|---:|---:|---:|---:|
| comparaison · LogisticRegression | 0.7773 | 0.7781 | 0.7777 | 0.7773 |
| comparaison · LinearSVC | 0.7833 | 0.7833 | 0.7834 | 0.7833 |
| comparaison · RandomForest | 0.7442 | 0.7459 | 0.7442 | 0.7449 |
| comparaison · GradientBoosting | 0.6982 | 0.7017 | 0.6987 | 0.6997 |
| ablation · sans_NOM | 0.6860 | 0.6862 | 0.6862 | 0.6860 |
| ablation · sans_prix | 0.7730 | 0.7733 | 0.7733 | 0.7730 |
| ablation · sans_remboursement | 0.7841 | 0.7843 | 0.7843 | 0.7841 |
| ablation · sans_DCI1 | 0.7976 | 0.7979 | 0.7976 | 0.7978 |

Les résultats sont évalués sur un split groupé NOM + DCI1. Les performances peuvent rester optimistes si le nom ou certains prix/remboursements codent indirectement l’étiquette; comparer les ablations avant toute interprétation.