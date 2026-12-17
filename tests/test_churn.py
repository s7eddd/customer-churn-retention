import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from churn.data import add_features, clean  # noqa: E402
from churn.model import ranking_metrics  # noqa: E402
from churn.retention import (expected_net_value, next_best_action, risk_tier,  # noqa: E402
                             strategy_outcome)


def raw_customer(**overrides):
    row = {
        "customerID": "0001-TEST", "gender": "Male", "SeniorCitizen": 0, "Partner": "No",
        "Dependents": "No", "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes", "StreamingMovies": "No",
        "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
        "MonthlyCharges": 80.0, "TotalCharges": "160.0", "Churn": "Yes",
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_blank_total_charges_become_zero():
    df = clean(raw_customer(tenure=0, TotalCharges=" "))
    assert df.loc[0, "TotalCharges"] == 0.0
    assert df.loc[0, "Churn"] == 1


def test_feature_engineering():
    df = add_features(clean(raw_customer()))
    assert df.loc[0, "num_services"] == 3  # phone, streaming TV and internet
    assert df.loc[0, "is_new_customer"] == 1
    assert df.loc[0, "auto_pay"] == 0
    assert df.loc[0, "has_protection"] == 0


def test_next_best_action_follows_the_top_driver():
    customer = add_features(clean(raw_customer())).iloc[0]
    assert next_best_action(customer, ["Contract", "tenure"]) == "Offer a discounted 12 month contract"
    assert next_best_action(customer, ["tenure"]) == "Welcome call from the customer success team"


def test_action_is_skipped_when_the_driver_does_not_apply():
    customer = add_features(clean(raw_customer(Contract="Two year", tenure=40))).iloc[0]
    assert next_best_action(customer, ["Contract", "tenure"]) == "Personal check-in call"


def test_risk_tiers():
    assert risk_tier(0.8, 0.6, 0.3) == "High"
    assert risk_tier(0.4, 0.6, 0.3) == "Medium"
    assert risk_tier(0.1, 0.6, 0.3) == "Low"


def test_expected_value_and_strategy_outcome():
    ev = expected_net_value(np.array([0.9, 0.1]), np.array([1000.0, 1000.0]), cost=50, success=0.3)
    assert np.allclose(ev, [220.0, -20.0])
    result = strategy_outcome(np.array([True, True, False]), np.array([True, False, True]),
                              np.array([1000.0, 500.0, 800.0]), cost=50, success=0.3)
    assert result["churners_reached"] == 1
    assert result["net_benefit"] == 0.3 * 1000 - 100


def test_ranking_metrics_on_a_perfect_ranking():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    scores = np.linspace(1, 0, 10)
    m = ranking_metrics(y, scores, top_share=0.2)
    assert m["roc_auc"] == 1.0
    assert m["recall_top_20pct"] == 1.0
    assert m["lift_top_20pct"] == 5.0
