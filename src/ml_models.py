import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)


from data_loader import X_train, X_test, y_train, y_test, X


import os
os.makedirs("results", exist_ok=True)


print("\n===== Logistic Regression =====")

lr = LogisticRegression(max_iter=2000)
lr.fit(X_train, y_train)

lr_preds = lr.predict(X_test)
lr_accuracy = accuracy_score(y_test, lr_preds)

print("Logistic Regression Accuracy:", lr_accuracy)
print(classification_report(y_test, lr_preds))


lr_results = {
    "model": "Logistic Regression",
    "accuracy": lr_accuracy
}

with open("results/logistic_regression_results.json", "w") as f:
    json.dump(lr_results, f, indent=4)


ConfusionMatrixDisplay.from_predictions(
    y_test,
    lr_preds,
    xticks_rotation=45,
    cmap="Blues"
)
plt.title("Confusion Matrix - Logistic Regression")
plt.tight_layout()
plt.savefig("results/confusion_matrix_logistic_regression.png")
plt.close()


print("\n===== Random Forest =====")

rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)

rf_preds = rf.predict(X_test)
rf_accuracy = accuracy_score(y_test, rf_preds)

print("Random Forest Accuracy:", rf_accuracy)

# Save RF results
rf_results = {
    "model": "Random Forest",
    "accuracy": rf_accuracy
}

with open("results/random_forest_results.json", "w") as f:
    json.dump(rf_results, f, indent=4)

# Confusion Matrix - RF
ConfusionMatrixDisplay.from_predictions(
    y_test,
    rf_preds,
    xticks_rotation=45,
    cmap="Greens"
)
plt.title("Confusion Matrix - Random Forest")
plt.tight_layout()
plt.savefig("results/confusion_matrix_random_forest.png")
plt.close()


print("\n===== Feature Importance (Random Forest) =====")

importances = rf.feature_importances_
gene_names = X.columns

importance_df = pd.DataFrame({
    "gene": gene_names,
    "importance": importances
})

top_20_genes = importance_df.sort_values(
    by="importance",
    ascending=False
).head(20)


top_20_genes.to_csv(
    "results/top_20_important_genes.csv",
    index=False
)


plt.figure(figsize=(8, 6))
plt.barh(top_20_genes["gene"], top_20_genes["importance"])
plt.gca().invert_yaxis()
plt.xlabel("Importance Score")
plt.title("Top 20 Important Genes (Random Forest)")
plt.tight_layout()
plt.savefig("results/top_20_important_genes.png")
plt.close()

print("Top 20 important genes saved.")
print("All results saved in /results/")
