
import os
import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)

from preprocessing import prepare_data
from xgboost import XGBClassifier


# Create models directory
os.makedirs("models", exist_ok=True)


# Load and prepare data
X_train, X_test, y_train, y_test, preprocessor = prepare_data(
    "data/loan_data.csv"
)


# Define models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_split=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42
    )
}


results = []

best_model = None
best_score = -1
best_name = None


# Train and evaluate
for name, model in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    probabilities = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)
    auc = roc_auc_score(y_test, probabilities)

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"ROC-AUC: {auc:.4f}")

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": auc
    })

    # Select model using F1 score
    if f1 > best_score:
        best_score = f1
        best_model = pipeline
        best_name = name


# Save best model
joblib.dump(best_model, "models/best_model.pkl")

# Save comparison results
results_df = pd.DataFrame(results)
results_df.to_csv("models/model_comparison.csv", index=False)

print("\n--- MODEL COMPARISON ---")
print(results_df.to_string(index=False))

print(f"\nBest model based on F1: {best_name}")
print("Model saved successfully!")
