"""Contrôles de l'absence de fuite par groupe."""
import pandas as pd
from src.split import split_data, group_keys

def test_group_split_has_no_shared_keys(tmp_path, monkeypatch):
    import src.split as split_module
    monkeypatch.setattr(split_module, "PROCESSED", tmp_path)
    frame = pd.DataFrame({"NOM": [f"produit {i}" for i in range(20)], "DCI1": [f"dci {i}" for i in range(20)], "PRINCEPS_GENERIQUE": ["P", "G"] * 10})
    train, test = split_data(frame, test_size=0.2, seed=42)
    assert not (set(group_keys(train)) & set(group_keys(test)))
