"""
Model 1 preprocessing: predict whether machine failure occurs.
Input: Data/processed/ai4i2020_cleaned.csv
Output: Data/processed/model1/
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
    OUTPUT_DIR = BASE_DIR / "Data" / "processed" / "model1"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 2. Load cleaned dataset
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {DATA_PATH}\n"
            "Run the data-cleaning script first."
        )

    df = pd.read_csv(DATA_PATH)
    print("Dataset loaded successfully:", df.shape)

    # 3. Select features and corrected target
    base_features = [
        "Type", "Air temperature [K]", "Process temperature [K]",
        "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"
    ]
    engineered_features = ["Temperature Difference [K]", "Mechanical Power Proxy"]
    features = base_features + engineered_features
    target = "Machine failure corrected"

    required_columns = base_features + [target]
    missing_columns = [c for c in required_columns if c not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    # 4. Feature engineering from input sensor columns only (no target leakage)
    df["Temperature Difference [K]"] = (
        df["Process temperature [K]"] - df["Air temperature [K]"]
    )
    # Combined mechanical-load indicator (torque multiplied by rotational speed).
    df["Mechanical Power Proxy"] = (
        df["Torque [Nm]"] * df["Rotational speed [rpm]"]
    )

    # 5. Separate X and y
    X = df[features].copy()
    y = df[target].copy()

    if X.isnull().any().any() or y.isnull().any():
        raise ValueError("Missing values found in selected features or target.")
    if not set(y.unique()).issubset({0, 1}):
        raise ValueError(f"{target} must contain only 0 and 1.")

    # 5. Identify categorical and numerical columns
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

    # 6. Split before fitting preprocessing to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # 7. Build preprocessing transformer
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_features),
            ("cat", make_one_hot_encoder(), categorical_features)
        ]
    )

    # 8. Fit only on training data; transform test data with same fitted rules
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out()

    # 9. Calculate balanced sample weights from TRAINING labels only.
    # These weights can be passed to estimators that support sample_weight.
    train_sample_weights = compute_sample_weight(
        class_weight="balanced", y=y_train
    )
    class_weight_values = {
        str(int(label)): float(weight)
        for label, weight in zip(
            np.unique(y_train),
            len(y_train) / (len(np.unique(y_train)) * np.bincount(y_train.astype(int)))
        )
    }

    # 10. Save fitted preprocessor and processed arrays
    joblib.dump(preprocessor, OUTPUT_DIR / "preprocessor_model1.joblib")

    (OUTPUT_DIR / "feature_engineering_notes.txt").write_text(
        "Temperature Difference [K]: Process temperature minus air temperature; "
        "represents the temperature gap.\n"
        "Mechanical Power Proxy: Torque multiplied by rotational speed; "
        "represents a combined mechanical-load indicator.\n"
        "Both are calculated from input sensor columns only; no target is used."
    )
    counts = y.value_counts().reindex([0, 1], fill_value=0)
    imbalance_report = pd.DataFrame({
        "Class": [0, 1],
        "Count": [int(counts.loc[0]), int(counts.loc[1])],
        "Percentage": [float(counts.loc[0] / len(y) * 100), float(counts.loc[1] / len(y) * 100)]
    })
    imbalance_report.to_csv(OUTPUT_DIR / "class_imbalance_report.csv", index=False)
    pd.DataFrame([
        {"Class": int(label), "Balanced Weight": float(weight)}
        for label, weight in class_weight_values.items()
    ]).to_csv(OUTPUT_DIR / "class_weights_model1.csv", index=False)

    np.savez_compressed(
        OUTPUT_DIR / "model1_data.npz",
        X_train=X_train_processed,
        X_test=X_test_processed,
        y_train=y_train.to_numpy(),
        y_test=y_test.to_numpy(),
        train_sample_weights=train_sample_weights,
        feature_names=feature_names
    )

    # 10. Report
    print("\nMODEL 1 PREPROCESSING COMPLETED")
    print("X_train:", X_train_processed.shape)
    print("X_test: ", X_test_processed.shape)
    print("\nTraining target counts:")
    print(y_train.value_counts().sort_index())
    print("\nTesting target counts:")
    print(y_test.value_counts().sort_index())
    print("\nEngineered features:", engineered_features)
    print("\nClass imbalance report:")
    print(imbalance_report.to_string(index=False))
    print("\nBalanced training sample weights saved in model1_data.npz")
    print("\nSaved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
