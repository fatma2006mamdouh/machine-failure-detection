
import pandas as pd


from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = BASE_DIR / "Data" / "raw" / "ai4i2020.csv"
ANALYSIS_DIR = BASE_DIR / "Data" / "analysis"
PROCESSED_DIR = BASE_DIR / "Data" / "processed"

df = pd.read_csv(RAW_DATA_PATH)

print("=" * 50)
print("DATA VALIDATION")
print("=" * 50)

print("\nMachine types:")
print(df["Type"].value_counts())

print("\nUnique machine types:")
print(df["Type"].unique())

target_cols = [
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF"
]

print("\nTarget Columns Validation:")

for col in target_cols:
    unique_values = sorted(df[col].unique())

    print(f"{col}: {unique_values}")

    if set(unique_values).issubset({0, 1}):
        print("Status: Valid binary values")
    else:
        print("Status: Invalid values found!")

sensor_cols = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

print("\nNegative sensor values:")

for col in sensor_cols:
    negative_count = (df[col] < 0).sum()

    print(f"{col}: {negative_count}")


print("\nSensor value ranges:")

print(df[sensor_cols].agg(["min", "max", "mean"]).to_string())
