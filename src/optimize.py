
import os
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import (
    classification_report,
    f1_score,
    roc_auc_score
)

from preprocessing import prepare_data


os.makedirs("models", exist_ok=True)

# Load dataset
X_train, X_test, y_train, y_test, preprocessor = prepare_data(
    "data/loan_data.csv"
)

# Create pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        random_state=42,
        n_jobs=-1
    ))
])

# Hyperparameter search space
param_grid = {
    "classifier__n_estimators": [100, 200, 300],
    "classifier__max_depth": [8, 12, 16, None],
    "classifier__min_samples_split": [2, 5, 10],
    "classifier__min_samples_leaf": [1, 2, 4],
    "classifier__class_weight": ["balanced", "balanced_subsample"]
}

# Randomized search
search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_grid,
    n_iter=15,
    scoring="f1",
    cv=5,
    verbose=2,
    random_state=42,
    n_jobs=-1
)

print("Starting hyperparameter optimization...")

search.fit(X_train, y_train)

# Best model
best_model = search.best_estimator_

# Evaluate on test data
predictions = best_model.predict(X_test)
probabilities = best_model.predict_proba(X_test)[:, 1]

print("\n--- BEST PARAMETERS ---")
print(search.best_params_)

print("\n--- CROSS-VALIDATION F1 ---")
print(search.best_score_)

print("\n--- TEST CLASSIFICATION REPORT ---")
print(classification_report(y_test, predictions))

print("Test F1:", f1_score(y_test, predictions))
print("Test ROC-AUC:", roc_auc_score(y_test, probabilities))

# Save optimized model
joblib.dump(best_model, "models/optimized_model.pkl")

print("\nOptimized model saved successfully!")
