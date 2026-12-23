import pandas as pd


from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = BASE_DIR / "Data" / "raw" / "ai4i2020.csv"
ANALYSIS_DIR = BASE_DIR / "Data" / "analysis"
PROCESSED_DIR = BASE_DIR / "Data" / "processed"

df = pd.read_csv(RAW_DATA_PATH)

failure_cols = ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']

print("=" * 50)
print("MACHINE FAILURE DISTRIBUTION")
print("=" * 50)

print("\nMachine failure:")
print(df['Machine failure'].value_counts().sort_index())

print("\nMachine failure percentage:")
print(
    df['Machine failure']
    .value_counts(normalize=True)
    .sort_index()
    .mul(100)
)

print("\nFailure types count:")
print(df[failure_cols].sum().sort_values(ascending=False))

print("\nFailure Types Percentage:")
print(
    df[failure_cols]
    .mean()
    .mul(100)
    .sort_values(ascending=False)
)

df['number_of_failure_types'] = df[failure_cols].sum(axis=1)

print("\nNumber of Failure Types per Record:")
print(
    df['number_of_failure_types']
    .value_counts()
    .sort_index()
)

multiple = df[df['number_of_failure_types'] > 1]

print("\nRecords with Multiple Failure Types:")
print(len(multiple))

has_failure_type = df[failure_cols].any(axis=1)

print("\nConsistency Checks:")

print(
    "Machine failure = 1 but no failure type:",
    ((df['Machine failure'] == 1) & (~has_failure_type)).sum()
)

print(
    "Machine failure = 0 but at least one failure type:",
    ((df['Machine failure'] == 0) & has_failure_type).sum()
)
