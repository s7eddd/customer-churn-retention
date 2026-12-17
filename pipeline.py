"""Customer churn and retention pipeline.

1. Load and clean the Telco data and engineer features.
2. Compare four models with 5 fold cross validation on the training set.
3. Fit the best model and evaluate it once on a held out test set.
4. Explain every prediction with SHAP and turn the top reasons into a next best action.
5. Segment customers by risk and value and estimate the business impact of
   different contact strategies.

Usage:  python pipeline.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from churn.data import add_features, clean, feature_lists, load_raw  # noqa: E402
from churn.explain import global_importance, shap_by_feature, top_reasons  # noqa: E402
from churn.model import candidates, compare_models, ranking_metrics  # noqa: E402
from churn.retention import (expected_net_value, next_best_action, risk_tier,  # noqa: E402
                             segment, strategy_outcome)

warnings.filterwarnings("ignore", category=UserWarning)


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    seed = cfg["data"]["random_state"]
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)

    df = add_features(clean(load_raw(ROOT / cfg["data"]["path"], cfg["data"]["url"])))
    numeric, categorical = feature_lists(df)
    features = numeric + categorical
    X, y = df[features], df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg["data"]["test_size"], stratify=y, random_state=seed)
    print(f"{len(df)} customers, churn rate {y.mean():.1%}, {len(features)} features")

    # ---- model comparison on the training set only
    models = candidates(numeric, categorical, seed)
    comparison = compare_models(models, X_train, y_train, cfg["cv_folds"], seed)
    print(comparison.round(4).to_string(index=False))

    # pick the best tree model so that every prediction can be explained exactly with TreeSHAP
    tree_models = comparison[comparison.model != "Logistic Regression"]
    best_name = tree_models.iloc[0]["model"]
    best = models[best_name].fit(X_train, y_train)

    # ---- one honest evaluation on the untouched test set
    test_scores = best.predict_proba(X_test)[:, 1]
    metrics = ranking_metrics(y_test.values, test_scores)
    baseline = models["Logistic Regression"].fit(X_train, y_train)
    metrics["baseline_logreg_roc_auc"] = ranking_metrics(y_test.values, baseline.predict_proba(X_test)[:, 1])["roc_auc"]
    metrics["model"] = best_name
    # calibration check: average predicted probability vs actual churn rate per risk decile
    deciles = pd.qcut(test_scores, 10, labels=False, duplicates="drop")
    calib = pd.DataFrame({"decile": deciles, "predicted": test_scores, "actual": y_test.values})
    calib = calib.groupby("decile").mean().round(3)
    metrics["calibration_max_gap"] = float((calib.predicted - calib.actual).abs().max())
    print(json.dumps(metrics, indent=2))

    # ---- explanations
    shap_df = shap_by_feature(best, X_test, features)
    importance = global_importance(shap_df)
    reasons = top_reasons(shap_df)

    # ---- retention plan
    bcfg, scfg = cfg["business"], cfg["segments"]
    value = (X_test["MonthlyCharges"] * bcfg["value_horizon_months"]).values
    value_cut = float(np.median(value))
    scored = X_test[["Contract", "tenure", "MonthlyCharges", "InternetService", "PaymentMethod"]].copy()
    scored.insert(0, "customerID", df.loc[X_test.index, "customerID"])
    scored["churn_probability"] = test_scores.round(4)
    scored["risk_tier"] = [risk_tier(p, scfg["high_risk"], scfg["medium_risk"]) for p in test_scores]
    scored["segment"] = [segment(p, v, value_cut, scfg["high_risk"], scfg["medium_risk"])
                         for p, v in zip(test_scores, value)]
    scored["top_reasons"] = reasons.apply(lambda r: ", ".join(r))
    scored["next_best_action"] = [next_best_action(X_test.loc[i], reasons.loc[i]) for i in X_test.index]
    ev = expected_net_value(test_scores, value, bcfg["offer_cost"], bcfg["offer_success_rate"])
    scored["expected_net_value"] = ev.round(2)
    scored["contact"] = ev > 0
    scored["actually_churned"] = y_test.values
    scored = scored.sort_values("churn_probability", ascending=False)
    scored.to_csv(out / "customer_scores.csv", index=False)
    scored.head(20).to_csv(out / "customer_scores_sample.csv", index=False)

    # ---- business impact of different strategies, measured on the test set
    churned = y_test.values.astype(bool)
    cost, success = bcfg["offer_cost"], bcfg["offer_success_rate"]
    top20 = np.zeros(len(test_scores), dtype=bool)
    top20[np.argsort(-test_scores)[: int(0.2 * len(test_scores))]] = True
    rng = np.random.default_rng(seed)
    random20 = np.zeros(len(test_scores), dtype=bool)
    random20[rng.choice(len(test_scores), int(0.2 * len(test_scores)), replace=False)] = True
    strategies = {
        "Contact nobody": np.zeros(len(test_scores), dtype=bool),
        "Contact everyone": np.ones(len(test_scores), dtype=bool),
        "Random 20% of customers": random20,
        "Top 20% by churn score": top20,
        "Model: positive expected value": ev > 0,
    }
    impact = pd.DataFrame([{"strategy": k, **strategy_outcome(v, churned, value, cost, success)}
                           for k, v in strategies.items()])
    impact["revenue_at_risk"] = float(value[churned].sum())
    print(impact.round(0).to_string(index=False))

    seg_summary = (scored.groupby("segment")
                   .agg(customers=("customerID", "count"),
                        avg_churn_probability=("churn_probability", "mean"),
                        actual_churn_rate=("actually_churned", "mean"),
                        avg_monthly_charge=("MonthlyCharges", "mean"))
                   .round(3).reset_index())
    actions = (scored[scored.contact].groupby("next_best_action")
               .agg(customers=("customerID", "count"), actual_churn_rate=("actually_churned", "mean"))
               .sort_values("customers", ascending=False).round(3).reset_index())

    calib.to_csv(out / "calibration_by_decile.csv")
    comparison.round(4).to_csv(out / "model_comparison.csv", index=False)
    impact.round(2).to_csv(out / "business_impact.csv", index=False)
    seg_summary.to_csv(out / "segments.csv", index=False)
    actions.to_csv(out / "actions.csv", index=False)
    importance.round(4).rename("mean_abs_shap").to_csv(out / "feature_importance.csv")
    (out / "metrics.json").write_text(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                                   for k, v in metrics.items()}, indent=2))
    print(seg_summary.to_string(index=False))
    print(actions.to_string(index=False))
    print(importance.head(10).round(4).to_string())


if __name__ == "__main__":
    main()
