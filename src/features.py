"""Construction du prétraitement sklearn, ajusté uniquement dans le pipeline."""
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np
import pandas as pd
from src.config import TEXT_COLUMNS, NUMERIC_COLUMNS, CATEGORICAL_COLUMNS

class TextColumn(BaseEstimator, TransformerMixin):
    """Sélectionne une colonne texte depuis le DataFrame."""
    def __init__(self, column: str): self.column = column
    def fit(self, X, y=None): return self
    def transform(self, X): return X[self.column].fillna("").astype(str).to_numpy()

def build_preprocessor(disabled_groups: list[str] | None = None) -> ColumnTransformer:
    """Crée les transformations; disabled_groups accepte des noms de colonnes."""
    disabled = set(disabled_groups or [])
    transforms = []
    for col in TEXT_COLUMNS:
        if col in disabled: continue
        word = TfidfVectorizer(ngram_range=(1, 2), max_features=12000, sublinear_tf=True)
        char = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), max_features=12000, min_df=2, sublinear_tf=True)
        transforms.append((f"texte_{col.lower()}", Pipeline([("select", TextColumn(col)), ("tfidf", FeatureUnion([("mots", word), ("caracteres", char)]))]), [col]))
    nums = [c for c in NUMERIC_COLUMNS if c not in disabled]
    cats = [c for c in CATEGORICAL_COLUMNS if c not in disabled]
    if nums:
        transforms.append(("numeriques", Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)), ("scale", StandardScaler())]), nums))
    if cats:
        transforms.append(("categories", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cats))
    return ColumnTransformer(transforms, remainder="drop", sparse_threshold=0.3)
