
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/loan_data.csv")

# 1. Separate numerical and categorical columns
numerical_cols = df.select_dtypes(include="number").columns.tolist()
categorical_cols = df.select_dtypes(exclude="number").columns.tolist()

print("\n--- NUMERICAL FEATURES ---")
print(numerical_cols)

print("\n--- CATEGORICAL FEATURES ---")
print(categorical_cols)

# 2. Numerical feature analysis
print("\n--- NUMERICAL SUMMARY ---")
print(df[numerical_cols].describe().T)

# 3. Categorical feature analysis
for col in categorical_cols:
    print(f"\n--- {col} ---")
    print(df[col].value_counts(dropna=False))

# 4. Investigate suspicious ages
print("\n--- AGE ABOVE 100 ---")
print(df[df["person_age"] > 100])

# 5. Check employment experience
print("\n--- EMPLOYMENT EXPERIENCE CHECK ---")
print(df[df["person_emp_exp"] > df["person_age"]])

# 6. Check credit history against age
print("\n--- CREDIT HISTORY CHECK ---")
print(
    df[
        df["cb_person_cred_hist_length"] > df["person_age"]
    ]
)

# 7. Target distribution
print("\n--- TARGET DISTRIBUTION ---")
print(df["loan_status"].value_counts(normalize=True))

# 8. Target relationship with categorical features
for col in categorical_cols:
    print(f"\n--- TARGET VS {col} ---")
    print(pd.crosstab(
        df[col],
        df["loan_status"],
        normalize="index"
    ).round(3))

# 9. Correlation analysis
plt.figure(figsize=(12, 8))

correlation = df[numerical_cols].corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Numerical Feature Correlation")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.show()

# 10. Target distribution visualization
sns.countplot(data=df, x="loan_status")

plt.title("Loan Status Distribution")
plt.savefig("target_distribution.png")
plt.show()

print("\nEDA completed successfully!")
