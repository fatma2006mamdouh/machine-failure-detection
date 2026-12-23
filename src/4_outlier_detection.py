
import pandas as pd


from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = BASE_DIR / "Data" / "raw" / "ai4i2020.csv"
ANALYSIS_DIR = BASE_DIR / "Data" / "analysis"
PROCESSED_DIR = BASE_DIR / "Data" / "processed"

df = pd.read_csv(RAW_DATA_PATH)

sensor_cols = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

print("=" * 50)
print("OUTLIER DETECTION USING IQR")
print("=" * 50)

for col in sensor_cols:

    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = df[
        (df[col] < lower_bound) |
        (df[col] > upper_bound)
    ]

    outlier_count = len(outliers)
    outlier_percentage = (outlier_count / len(df)) * 100

    print(f"\nSensor: {col}")
    print(f"Q1: {Q1:.2f}")
    print(f"Q3: {Q3:.2f}")
    print(f"IQR: {IQR:.2f}")
    print(f"Lower Bound: {lower_bound:.2f}")
    print(f"Upper Bound: {upper_bound:.2f}")
    print(f"Outliers Count: {outlier_count}")
    print(f"Outliers Percentage: {outlier_percentage:.2f}%")
    
    lower_outliers = df[col] < lower_bound
    upper_outliers = df[col] > upper_bound

    print(f"Lower Outliers: {lower_outliers.sum()}")
    print(f"Upper Outliers: {upper_outliers.sum()}")

    failure_in_outliers = df.loc[
        lower_outliers | upper_outliers,
        "Machine failure"
    ].sum()

    print(f"Machine Failures in Outliers: {failure_in_outliers}")

    failure_rate = (
        failure_in_outliers / outlier_count * 100
        if outlier_count > 0 else 0
    )

    print(f"Failure Rate in Outliers: {failure_rate:.2f}%")

    print(
    "Failures in Lower Outliers:",
    df.loc[lower_outliers, "Machine failure"].sum()
    )

    print(
        "Failures in Upper Outliers:",
        df.loc[upper_outliers, "Machine failure"].sum()
    )
