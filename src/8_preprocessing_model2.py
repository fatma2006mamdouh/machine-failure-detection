"""
Model 2 preprocessing: diagnose known machine-failure types (multi-label).
Input: Data/processed/ai4i2020_cleaned.csv
Output: Data/processed/model2/
"""

import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.utils.class_weight import compute_sample_weight


def make_one_hot_encoder():
    """Support both newer and older scikit-learn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def main():
    # 1. Project paths
    BASE_DIR = Path(__file__).resolve().parents[1]
    DATA_PATH = BASE_DIR / "Data" / "processed" / "ai4i2020_cleaned.csv"
    OUTPUT_DIR = BASE_DIR / "Data" / "processed" / "model2"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 2. Load cleaned dataset
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {DATA_PATH}\n"
            "Run the data-cleaning script first."
        )

    df = pd.read_csv(DATA_PATH)
    print("Dataset loaded successfully:", df.shape)

    # 3. Select sensor features and failure-type targets
    base_features = [
        "Type", "Air temperature [K]", "Process temperature [K]",
        "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"
    ]
    engineered_features = ["Temperature Difference [K]", "Mechanical Power Proxy"]
    features = base_features + engineered_features
    targets = ["TWF", "HDF", "PWF", "OSF", "RNF", "Unknown Failure Reason"]
    required_columns = base_features + targets + [
        "Machine failure corrected",
        "Unknown Failure Reason"
    ]

    missing_columns = [c for c in required_columns if c not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    # 4. Keep all corrected machine failure records,
    # including records with unknown failure reasons.
    failure_mask = df["Machine failure corrected"] == 1
    df_model2 = df.loc[failure_mask].copy()

    print("Total failure records for Model 2:", len(df_model2))
    print(
        "Unknown-reason records included:",
        int(df_model2["Unknown Failure Reason"].sum())
    )

    if df_model2.empty:
        raise ValueError("No machine failure records found for Model 2.")

    # 5. Feature engineering from input sensor columns only (no target leakage)
    df_model2["Temperature Difference [K]"] = (
        df_model2["Process temperature [K]"] - df_model2["Air temperature [K]"]
    )
    df_model2["Mechanical Power Proxy"] = (
        df_model2["Torque [Nm]"] * df_model2["Rotational speed [rpm]"]
    )

    # 6. Separate X and multi-label y
    X = df_model2[features].copy()
    y = df_model2[targets].copy()

    if X.isnull().any().any() or y.isnull().any().any():
        raise ValueError("Missing values found in selected features or targets.")
    if not y.isin([0, 1]).all().all():
        raise ValueError("Failure-type targets must contain only 0 and 1.")

    # 6. Identify categorical and numerical columns
    categorical_features = ["Type"]
    numerical_features = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Temperature Difference [K]",
        "Mechanical Power Proxy"
    ]

    # 7. Split records. Stratify by one-vs-multiple labels to avoid
    # singleton strata while approximately preserving label cardinality.
    label_cardinality_group = (y.sum(axis=1) > 1).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=label_cardinality_group
    )

    # 8. Build preprocessing transformer
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_features),
            ("cat", make_one_hot_encoder(), categorical_features)
        ]
    )

    # 9. Fit only on training data; transform test data with same fitted rules
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out()

    # 10. Calculate balanced sample weights separately for each target.
    # Model 2 is multi-label: each target can have a different imbalance ratio.
    train_sample_weights = np.column_stack([
        compute_sample_weight("balanced", y_train[target_name])
        for target_name in targets
    ])
    class_weight_rows = []
    for target_name in targets:
        counts = y_train[target_name].value_counts().reindex([0, 1], fill_value=0)
        n = len(y_train)
        for class_value in [0, 1]:
            weight = (n / (2 * counts.loc[class_value])) if counts.loc[class_value] else np.nan
            class_weight_rows.append({
                "Target": target_name,
                "Class": class_value,
                "Training Count": int(counts.loc[class_value]),
                "Balanced Weight": float(weight) if pd.notna(weight) else np.nan
            })

    # 11. Save fitted preprocessor and processed arrays
    joblib.dump(preprocessor, OUTPUT_DIR / "preprocessor_model2.joblib")

    (OUTPUT_DIR / "feature_engineering_notes.txt").write_text(
        "Temperature Difference [K]: Process temperature minus air temperature; "
        "represents the temperature gap.\n"
        "Mechanical Power Proxy: Torque multiplied by rotational speed; "
        "represents a combined mechanical-load indicator.\n"
        "Both are calculated from input sensor columns only; no failure target is used."
    )
    imbalance_rows = []
    for target_name in targets:
        counts = y[target_name].value_counts().reindex([0, 1], fill_value=0)
        for class_value in [0, 1]:
            imbalance_rows.append({
                "Target": target_name, "Class": class_value,
                "Count": int(counts.loc[class_value]),
                "Percentage": float(counts.loc[class_value] / len(y) * 100)
            })
    imbalance_report = pd.DataFrame(imbalance_rows)
    imbalance_report.to_csv(OUTPUT_DIR / "class_imbalance_report.csv", index=False)
    pd.DataFrame(class_weight_rows).to_csv(
        OUTPUT_DIR / "class_weights_model2.csv", index=False
    )

    np.savez_compressed(
        OUTPUT_DIR / "model2_data.npz",
        X_train=X_train_processed,
        X_test=X_test_processed,
        y_train=y_train.to_numpy(),
        y_test=y_test.to_numpy(),
        train_sample_weights=train_sample_weights,
        feature_names=feature_names,
        target_names=np.array(targets)
    )

    # 11. Report each target's positive count in both splits
    print("\nMODEL 2 PREPROCESSING COMPLETED")
    print("X_train:", X_train_processed.shape)
    print("X_test: ", X_test_processed.shape)
    print("\nTraining positive counts by failure type:")
    print(y_train.sum(axis=0).astype(int))
    print("\nTesting positive counts by failure type:")
    print(y_test.sum(axis=0).astype(int))
    print("\nNote: the split stratifies one-vs-multiple failure labels;")
    print("it does not guarantee identical proportions for every target.")
    print("\nEngineered features:", engineered_features)
    print("\nClass imbalance report:")
    print(imbalance_report.to_string(index=False))
    print("\nPer-target balanced training sample weights saved in model2_data.npz")
    print("\nSaved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
