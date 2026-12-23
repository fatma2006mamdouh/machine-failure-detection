"""Shared, read-only access to the team's Model 1 artifacts."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "Data/training/model 1/best_model1.joblib"
PREP = ROOT / "Data/processed/model1/preprocessor_model1.joblib"
NPZ = ROOT / "Data/processed/model1/model1_data.npz"
CSV = ROOT / "Data/processed/ai4i2020_cleaned.csv"
NUM = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
       "Torque [Nm]", "Tool wear [min]"]
RAW = ["Type"] + NUM
FEATURES = RAW + ["Temperature Difference [K]", "Mechanical Power Proxy"]
TARGET = "Machine failure corrected"


def engineer(df):
    df = df.copy()
    df["Temperature Difference [K]"] = df["Process temperature [K]"] - df["Air temperature [K]"]
    df["Mechanical Power Proxy"] = df["Torque [Nm]"] * df["Rotational speed [rpm]"]
    return df


def load():
    for p in (MODEL, PREP, NPZ, CSV):
        if not p.exists():
            raise FileNotFoundError(f"Required file missing: {p.relative_to(ROOT)}")
    return joblib.load(MODEL), joblib.load(PREP)


def split():
    """Recreate the team's split (src/7_preprocessing_model1.py)."""
    df = engineer(pd.read_csv(CSV))
    return train_test_split(df, test_size=0.2, random_state=42, stratify=df[TARGET])


def shap_failure(model, X):
    """SHAP values and base value for class 1, in probability units."""
    est = model.steps[-1][1]
    ex = shap.TreeExplainer(est)
    v = ex.shap_values(X)
    v = v[1] if isinstance(v, list) else v[..., 1]
    return np.asarray(v), float(np.ravel(ex.expected_value)[-1])
