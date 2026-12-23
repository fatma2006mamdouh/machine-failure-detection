import pandas as pd
import numpy as np


from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = BASE_DIR / "Data" / "raw" / "ai4i2020.csv"
ANALYSIS_DIR = BASE_DIR / "Data" / "analysis"
PROCESSED_DIR = BASE_DIR / "Data" / "processed"

df = pd.read_csv(RAW_DATA_PATH)

print("=" * 50)
print("DATASET OVERVIEW")
print("=" * 50)

print(df.head())
print(df.shape)
print(df.columns.to_list())
df.info()
print(df.describe())
print(df.isnull().sum())
print(df.duplicated().sum())
print(df.nunique())
print(df.sample(5, random_state=42))
