"""Explore clinic_appointments.csv without modifying the original file."""

import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 120)
pd.set_option("display.max_colwidth", 40)

df = pd.read_csv("clinic_appointments.csv")

print("=" * 70)
print("1. DATASET SHAPE")
print("=" * 70)
print(f"Rows: {df.shape[0]}")
print(f"Columns: {df.shape[1]}")

print("\n" + "=" * 70)
print("2. COLUMN NAMES AND DATA TYPES")
print("=" * 70)
print(df.dtypes.to_string())

print("\n" + "=" * 70)
print("3. FIRST FIVE ROWS")
print("=" * 70)
print(df.head())

print("\n" + "=" * 70)
print("4. MISSING VALUES PER COLUMN")
print("=" * 70)
missing = df.isna().sum()
print(missing.to_string())
print(f"\nTotal missing values: {missing.sum()}")

print("\n" + "=" * 70)
print("5. DUPLICATE ROWS")
print("=" * 70)
n_duplicates = df.duplicated().sum()
print(f"Number of duplicate rows: {n_duplicates}")

print("\n" + "=" * 70)
print("6. DESCRIPTIVE STATISTICS (NUMERICAL COLUMNS)")
print("=" * 70)
numeric_cols = df.select_dtypes(include="number")
if numeric_cols.empty:
    print("No numerical columns found.")
else:
    print(numeric_cols.describe().to_string())

print("\n" + "=" * 70)
print("7. UNIQUE VALUES AND FREQUENCY COUNTS (CATEGORICAL COLUMNS)")
print("=" * 70)
categorical_cols = df.select_dtypes(include=["object", "category", "bool", "string"])
if categorical_cols.empty:
    print("No categorical columns found.")
else:
    for col in categorical_cols.columns:
        counts = df[col].value_counts(dropna=False)
        print(f"\nColumn: {col}")
        print(f"Number of unique values: {df[col].nunique(dropna=False)}")
        print(counts.to_string())
        print("-" * 40)
