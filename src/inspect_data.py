import pandas as pd

# Load dataset
df = pd.read_csv("data/loan_data.csv")

# Dataset overview
print("\n--- DATASET SHAPE ---")
print(df.shape)

print("\n--- FIRST 5 RECORDS ---")
print(df.head())

print("\n--- COLUMN INFORMATION ---")
print(df.info())

print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

print("\n--- DUPLICATE RECORDS ---")
print(df.duplicated().sum())

print("\n--- STATISTICAL SUMMARY ---")
print(df.describe(include="all"))

# Target variable analysis
print("\n--- TARGET DISTRIBUTION ---")
print(df["loan_status"].value_counts(dropna=False))

print("\n--- TARGET PERCENTAGES ---")
print(df["loan_status"].value_counts(normalize=True) * 100)