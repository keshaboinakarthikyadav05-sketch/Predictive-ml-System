
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    precision_recall_curve
)

from preprocessing import prepare_data


os.makedirs("reports", exist_ok=True)

# Load test dataset
X_train, X_test, y_train, y_test, _ = prepare_data(
    "data/loan_data.csv"
)

# Load trained model
model = joblib.load("models/best_model.pkl")

# Predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]


# 1. Classification report
print("\n--- CLASSIFICATION REPORT ---")
print(classification_report(y_test, y_pred))


# 2. Confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Class 0", "Class 1"],
    yticklabels=["Class 0", "Class 1"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.tight_layout()
plt.savefig("reports/confusion_matrix.png")
plt.show()


# 3. ROC curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.3f}")
plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()

plt.tight_layout()
plt.savefig("reports/roc_curve.png")
plt.show()


# 4. Precision-Recall curve
precision, recall, thresholds = precision_recall_curve(
    y_test, y_prob
)

plt.figure(figsize=(7, 5))
plt.plot(recall, precision)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")

plt.tight_layout()
plt.savefig("reports/precision_recall_curve.png")
plt.show()


# 5. Feature importance for tree-based models
classifier = model.named_steps["classifier"]

if hasattr(classifier, "feature_importances_"):

    preprocessor = model.named_steps["preprocessor"]

    feature_names = preprocessor.get_feature_names_out()

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": classifier.feature_importances_
    })

    importance_df = importance_df.sort_values(
        "Importance",
        ascending=False
    ).head(15)

    print("\n--- TOP 15 IMPORTANT FEATURES ---")
    print(importance_df.to_string(index=False))

    plt.figure(figsize=(10, 7))

    sns.barplot(
        data=importance_df,
        x="Importance",
        y="Feature"
    )

    plt.title("Top 15 Feature Importances")
    plt.tight_layout()
    plt.savefig("reports/feature_importance.png")
    plt.show()


print("\nEvaluation completed!")
