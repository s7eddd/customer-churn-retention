"""Turning churn scores into a retention plan: segments, next best action and business impact."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Which offer addresses which churn driver. A driver only gets its action when the
# customer actually has the risky value (for example a month to month contract).
ACTIONS = [
    ("Contract", lambda r: r["Contract"] == "Month-to-month",
     "Offer a discounted 12 month contract"),
    ("TechSupport", lambda r: r["TechSupport"] == "No",
     "Free 3 month tech support and security add-on"),
    ("OnlineSecurity", lambda r: r["OnlineSecurity"] == "No",
     "Free 3 month tech support and security add-on"),
    ("has_protection", lambda r: r["has_protection"] == 0,
     "Free 3 month tech support and security add-on"),
    ("PaymentMethod", lambda r: r["PaymentMethod"] == "Electronic check",
     "Small bill credit for switching to automatic payment"),
    ("auto_pay", lambda r: r["auto_pay"] == 0,
     "Small bill credit for switching to automatic payment"),
    ("tenure", lambda r: r["tenure"] <= 12,
     "Welcome call from the customer success team"),
    ("is_new_customer", lambda r: r["is_new_customer"] == 1,
     "Welcome call from the customer success team"),
    ("InternetService", lambda r: r["InternetService"] == "Fiber optic",
     "Plan review: move to a better value fibre bundle"),
    ("MonthlyCharges", lambda r: r["MonthlyCharges"] >= 70,
     "Plan review: move to a better value fibre bundle"),
]
DEFAULT_ACTION = "Personal check-in call"


def next_best_action(customer: pd.Series, reasons: list[str]) -> str:
    """Pick the offer for the strongest churn driver that we can actually act on."""
    for feature in reasons:
        for name, applies, action in ACTIONS:
            if name == feature and applies(customer):
                return action
    return DEFAULT_ACTION


def risk_tier(prob: float, high: float, medium: float) -> str:
    if prob >= high:
        return "High"
    if prob >= medium:
        return "Medium"
    return "Low"


def segment(prob: float, value: float, value_cut: float, high: float, medium: float) -> str:
    tier = risk_tier(prob, high, medium)
    worth = "high value" if value >= value_cut else "standard value"
    return f"{tier} risk, {worth}"


def expected_net_value(prob: np.ndarray, value: np.ndarray, cost: float, success: float) -> np.ndarray:
    """Expected gain from contacting a customer: chance they churn x chance the offer works x value, minus cost."""
    return prob * success * value - cost


def strategy_outcome(contacted: np.ndarray, churned: np.ndarray, value: np.ndarray,
                     cost: float, success: float) -> dict:
    """Realised result of a contact list, using what actually happened to each customer."""
    contacted = np.asarray(contacted, dtype=bool)
    churned = np.asarray(churned, dtype=bool)
    saved_value = success * value[contacted & churned].sum()
    spend = cost * contacted.sum()
    return {
        "customers_contacted": int(contacted.sum()),
        "churners_reached": int((contacted & churned).sum()),
        "share_of_churners_reached": float((contacted & churned).sum() / max(churned.sum(), 1)),
        "revenue_saved": float(saved_value),
        "offer_cost": float(spend),
        "net_benefit": float(saved_value - spend),
    }
