"""Compare baseline sensor features against engineered features on fixed splits."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "Data" / "processed" / "ai4i2020_cleaned.csv"
OUTPUT_DIR = BASE_DIR / "Data" / "processed" / "feature_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
BASE_FEATURES = ["Type", "Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
TARGETS = ["TWF", "HDF", "PWF", "OSF", "RNF"]

def make_features(frame, engineered=False):
    X = frame[BASE_FEATURES].copy()
    X["Type"] = X["Type"].map({"L": 0, "M": 1, "H": 2}).astype(int)
    if engineered:
        X["Temperature Difference [K]"] = frame["Process temperature [K]"] - frame["Air temperature [K]"]
        X["Mechanical Power Proxy"] = frame["Torque [Nm]"] * frame["Rotational speed [rpm]"]
    return X

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"{DATA_PATH} not found. Run 6_data_cleaning.py first.")
    df = pd.read_csv(DATA_PATH)
    results = []

    # Model 1: corrected binary failure target.
    y1 = df["Machine failure corrected"].astype(int)
    idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(idx, test_size=0.2, random_state=42, stratify=y1)
    for engineered in [False, True]:
        X = make_features(df, engineered)
        model = RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced", min_samples_leaf=2, n_jobs=-1)
        model.fit(X.iloc[train_idx], y1.iloc[train_idx])
        pred = model.predict(X.iloc[test_idx])
        results.append({"Model": "Model 1 - Binary failure", "Feature Set": "With engineered features" if engineered else "Baseline", "Accuracy": accuracy_score(y1.iloc[test_idx], pred), "Macro F1": f1_score(y1.iloc[test_idx], pred, average="macro", zero_division=0), "Positive-class F1": f1_score(y1.iloc[test_idx], pred, zero_division=0)})

    # Model 2: known failure records only; unknown reason records are not assigned a diagnosis.
    mask = (df["Machine failure corrected"] == 1) & (df["Unknown Failure Reason"] == 0) & (df[TARGETS].sum(axis=1) > 0)
    data = df.loc[mask].reset_index(drop=True)
    y2 = data[TARGETS].astype(int)
    groups = (y2.sum(axis=1) > 1).astype(int)
    idx = np.arange(len(data))
    train_idx, test_idx = train_test_split(idx, test_size=0.2, random_state=42, stratify=groups)
    for engineered in [False, True]:
        X = make_features(data, engineered)
        estimator = RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced", min_samples_leaf=2, n_jobs=-1)
        model = MultiOutputClassifier(estimator)
        model.fit(X.iloc[train_idx], y2.iloc[train_idx])
        pred = model.predict(X.iloc[test_idx])
        scores = [f1_score(y2.iloc[test_idx, i], pred[:, i], zero_division=0) for i in range(len(TARGETS))]
        results.append({"Model": "Model 2 - Failure type diagnosis", "Feature Set": "With engineered features" if engineered else "Baseline", "Macro F1": float(np.mean(scores)), "Per-label F1": "; ".join(f"{name}: {score:.3f}" for name, score in zip(TARGETS, scores))})

    result_df = pd.DataFrame(results)
    output = OUTPUT_DIR / "before_after_feature_engineering.csv"
    result_df.to_csv(output, index=False)
    print("\\nBEFORE / AFTER FEATURE ENGINEERING")
    print(result_df.to_string(index=False))
    print("\\nSaved:", output)
    print("Note: comparison uses the same fixed split and class weights for both feature sets. It does not overwrite final models.")

if __name__ == "__main__":
    main()
