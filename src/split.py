"""Découpage groupé afin d'isoler les produits entre train et test."""
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from src.config import PROCESSED, TARGET, load_params

def group_keys(df: pd.DataFrame) -> pd.Series:
    """Construit une clé stable NOM + DCI1."""
    return df["NOM"].fillna("").astype(str) + "||" + df["DCI1"].fillna("").astype(str)

def split_data(frame: pd.DataFrame, test_size: float | None = None, seed: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retourne un split groupé et vérifie l'absence de fuite par groupe."""
    params = load_params()
    size = test_size if test_size is not None else params["test_size"]
    random_state = seed if seed is not None else params["seed"]
    groups = group_keys(frame)
    splitter = GroupShuffleSplit(n_splits=1, test_size=size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(frame, frame[TARGET], groups))
    train, test = frame.iloc[train_idx].copy(), frame.iloc[test_idx].copy()
    overlap = set(group_keys(train)) & set(group_keys(test))
    if overlap:
        raise AssertionError(f"Fuite de groupes entre train et test: {len(overlap)}")
    PROCESSED.mkdir(parents=True, exist_ok=True)
    train.to_csv(PROCESSED / "train.csv", index=False)
    test.to_csv(PROCESSED / "test.csv", index=False)
    return train, test

if __name__ == "__main__":
    split_data(pd.read_csv(PROCESSED / "medicaments.csv"))
