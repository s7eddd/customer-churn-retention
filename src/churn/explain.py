"""SHAP explanations, grouped back to the original business features."""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap


def shap_by_feature(pipeline, X: pd.DataFrame, original_features: list[str]) -> pd.DataFrame:
    """SHAP value per customer and original feature.

    One hot encoding splits a column such as Contract into several dummy columns.
    Their SHAP values are added back together so every explanation talks about the
    real business feature (Contract), not an encoded column (Contract_Month-to-month).
    """
    prep, model = pipeline.named_steps["prep"], pipeline.named_steps["model"]
    X_enc = pd.DataFrame(prep.transform(X), columns=prep.get_feature_names_out(), index=X.index)
    values = shap.TreeExplainer(model).shap_values(X_enc)
    if isinstance(values, list):  # some versions return one array per class
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 1]
    enc_cols = list(X_enc.columns)
    grouped = {}
    for feat in original_features:
        idx = [i for i, c in enumerate(enc_cols) if c == feat or c.startswith(f"{feat}_")]
        grouped[feat] = values[:, idx].sum(axis=1)
    return pd.DataFrame(grouped, index=X.index)


def global_importance(shap_df: pd.DataFrame) -> pd.Series:
    return shap_df.abs().mean().sort_values(ascending=False)


def top_reasons(shap_df: pd.DataFrame, n: int = 3) -> pd.Series:
    """The n features pushing each customer most strongly towards churn."""
    def pick(row: pd.Series) -> list[str]:
        pos = row[row > 0].sort_values(ascending=False)
        return list(pos.index[:n])
    return shap_df.apply(pick, axis=1)
