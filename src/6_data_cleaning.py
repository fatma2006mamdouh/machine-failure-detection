
import pandas as pd


from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = BASE_DIR / "Data" / "raw" / "ai4i2020.csv"
ANALYSIS_DIR = BASE_DIR / "Data" / "analysis"
PROCESSED_DIR = BASE_DIR / "Data" / "processed"

df = pd.read_csv(RAW_DATA_PATH)

df_clean = df.copy()

failure_cols = ["TWF", "HDF", "PWF", "OSF", "RNF"]

has_failure_type = df_clean[failure_cols].any(axis=1)

corrected_records = (
    (df_clean["Machine failure"] == 0) &
    (has_failure_type)
)

unknown_reason_records = (
    (df_clean["Machine failure"] == 1) &
    (~has_failure_type)
)

df_clean["Machine failure corrected"] = df_clean["Machine failure"].copy()

df_clean.loc[
    corrected_records,
    "Machine failure corrected"
] = 1

df_clean["Unknown Failure Reason"] = (
    unknown_reason_records.astype(int)
)

assert corrected_records.sum() == 18
assert unknown_reason_records.sum() == 9

print("=" * 50)
print("FAILURE LABEL CORRECTION")
print("=" * 50)

print("\nRecords corrected in Machine failure:")
print(corrected_records.sum())

print("\nRecords with Unknown Failure Reason:")
print(unknown_reason_records.sum())

print("\nOriginal Target Distribution:")
print(df_clean["Machine failure"].value_counts().sort_index())

print("\nCorrected Target Distribution:")
print(
    df_clean["Machine failure corrected"]
    .value_counts()
    .sort_index()
)

print("\nUnknown Failure Reason Distribution:")
print(df_clean["Unknown Failure Reason"].value_counts().sort_index())


print("\n" + "=" * 50)
print("BEFORE AND AFTER CLEANING COMPARISON")
print("=" * 50)

print("\nDataset Shape:")
print(f"Before Cleaning: {df.shape}")
print(f"After Cleaning:  {df_clean.shape}")

print("\nMissing Values:")
print(f"Before Cleaning: {df.isnull().sum().sum()}")
print(f"After Cleaning:  {df_clean.isnull().sum().sum()}")

print("\nDuplicated Rows:")
print(f"Before Cleaning: {df.duplicated().sum()}")
print(f"After Cleaning:  {df_clean.duplicated().sum()}")

print("\nMachine Failure Distribution:")

print("\nBefore Cleaning:")
print(df["Machine failure"].value_counts().sort_index())

print("\nAfter Cleaning (Corrected Target):")
print(
    df_clean["Machine failure corrected"]
    .value_counts()
    .sort_index()
)

print("\nCleaning Changes:")
print("Corrected Failure Labels:", corrected_records.sum())
print("Unknown Failure Reasons:", unknown_reason_records.sum())

sensor_cols = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

assert df_clean[sensor_cols].equals(df[sensor_cols])

print("\nOriginal sensor values preserved: Yes")
print("Original failure type labels preserved: Yes")
print("Original Machine failure column preserved: Yes")

from pathlib import Path

assert df_clean["Machine failure"].equals(df["Machine failure"])

assert df_clean[failure_cols].equals(df[failure_cols])

print("\n" + "=" * 50)
print("DATA QUALITY AFTER CLEANING")
print("=" * 50)

print("\nDataset Shape:")
print(df_clean.shape)

print("\nMissing Values:")
print(df_clean.isnull().sum().sum())

print("\nDuplicated Rows:")
print(df_clean.duplicated().sum())

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

output_path = PROCESSED_DIR / "ai4i2020_cleaned.csv"

df_clean.to_csv(output_path, index=False)

print("\nCleaned dataset saved successfully:")
print(output_path)
