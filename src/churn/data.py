"""Loading, cleaning and feature engineering for the Telco churn data."""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

SERVICES = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]


def load_raw(path: str | Path, url: str | None = None) -> pd.DataFrame:
    """Read the CSV, downloading it first if it is not in the data folder yet."""
    path = Path(path)
    if not path.exists():
        if not url:
            raise FileNotFoundError(f"{path} not found")
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # 11 brand new customers have a blank TotalCharges because they have not been billed yet
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip().replace("", np.nan))
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["num_services"] = (df[SERVICES] == "Yes").sum(axis=1) + (df["InternetService"] != "No").astype(int)
    df["avg_monthly_spend"] = np.where(df["tenure"] > 0, df["TotalCharges"] / df["tenure"].clip(lower=1),
                                       df["MonthlyCharges"])
    df["charge_increase"] = df["MonthlyCharges"] - df["avg_monthly_spend"]
    df["is_new_customer"] = (df["tenure"] <= 6).astype(int)
    df["has_protection"] = ((df["OnlineSecurity"] == "Yes") | (df["TechSupport"] == "Yes")).astype(int)
    df["auto_pay"] = df["PaymentMethod"].str.contains("automatic").astype(int)
    return df


def feature_lists(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    drop = {"customerID", "Churn"}
    numeric = [c for c in df.columns if c not in drop and pd.api.types.is_numeric_dtype(df[c])]
    categorical = [c for c in df.columns if c not in drop and c not in numeric]
    return numeric, categorical
