"""Candidate models, cross validation and final evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


def preprocessor(numeric: list[str], categorical: list[str], scale: bool) -> ColumnTransformer:
    num_step = StandardScaler() if scale else "passthrough"
    return ColumnTransformer([
        ("num", num_step, numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ], verbose_feature_names_out=False)


def candidates(numeric: list[str], categorical: list[str], seed: int) -> dict[str, Pipeline]:
    """Four models, from a simple baseline to gradient boosting.

    No class reweighting is used, so the predicted probabilities stay close to real
    churn rates. That matters because the retention plan multiplies them by money.
    """
    return {
        "Logistic Regression": Pipeline([
            ("prep", preprocessor(numeric, categorical, scale=True)),
            ("model", LogisticRegression(max_iter=2000, C=0.5)),
        ]),
        "Random Forest": Pipeline([
            ("prep", preprocessor(numeric, categorical, scale=False)),
            ("model", RandomForestClassifier(n_estimators=400, min_samples_leaf=5, max_features="sqrt",
                                             random_state=seed, n_jobs=-1)),
        ]),
        "XGBoost": Pipeline([
            ("prep", preprocessor(numeric, categorical, scale=False)),
            ("model", XGBClassifier(n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8,
                                    colsample_bytree=0.8, min_child_weight=3, eval_metric="logloss",
                                    random_state=seed, n_jobs=2)),
        ]),
        "LightGBM": Pipeline([
            ("prep", preprocessor(numeric, categorical, scale=False)),
            ("model", LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15,
                                     min_child_samples=30, subsample=0.8, subsample_freq=1,
                                     colsample_bytree=0.8, random_state=seed, verbose=-1)),
        ]),
    }


def compare_models(models: dict[str, Pipeline], X: pd.DataFrame, y: pd.Series, folds: int, seed: int) -> pd.DataFrame:
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    rows = []
    for name, pipe in models.items():
        scores = cross_validate(pipe, X, y, cv=cv, scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"})
        rows.append({
            "model": name,
            "cv_roc_auc": scores["test_roc_auc"].mean(),
            "cv_roc_auc_std": scores["test_roc_auc"].std(),
            "cv_pr_auc": scores["test_pr_auc"].mean(),
        })
    return pd.DataFrame(rows).sort_values("cv_pr_auc", ascending=False).reset_index(drop=True)


def ranking_metrics(y_true: np.ndarray, scores: np.ndarray, top_share: float = 0.2) -> dict:
    """ROC AUC, PR AUC and how well the model ranks: recall and lift in the top X% of customers."""
    y_true = np.asarray(y_true)
    order = np.argsort(-scores)
    k = int(len(scores) * top_share)
    top_hits = y_true[order[:k]].sum()
    return {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        f"recall_top_{int(top_share * 100)}pct": float(top_hits / y_true.sum()),
        f"precision_top_{int(top_share * 100)}pct": float(top_hits / k),
        f"lift_top_{int(top_share * 100)}pct": float((top_hits / k) / y_true.mean()),
        "base_churn_rate": float(y_true.mean()),
    }
