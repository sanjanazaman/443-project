import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
from data_loader import X_train, X_test, y_train, y_test


le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_test_enc = le.transform(y_test)


pca = PCA(n_components=50, random_state=42)
X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)

print("Original feature size:", X_train.shape[1])
print("Reduced feature size:", X_train_pca.shape[1])


lr_pca = LogisticRegression(max_iter=2000)
lr_pca.fit(X_train_pca, y_train)

y_pred_pca = lr_pca.predict(X_test_pca)
pca_accuracy = accuracy_score(y_test, y_pred_pca)

print("Logistic Regression Accuracy after PCA:", pca_accuracy)


import json

pca_results = {
    "model": "Logistic Regression + PCA (50 components)",
    "accuracy": pca_accuracy,
    "explained_variance_ratio_sum": float(np.sum(pca.explained_variance_ratio_))
}

with open("results/pca_logistic_regression_results.json", "w") as f:
    json.dump(pca_results, f, indent=4)


pca_2d = PCA(n_components=2, random_state=42)
X_vis = pca_2d.fit_transform(X_train)

plt.figure(figsize=(8, 6))

for label in np.unique(y_train_enc):
    plt.scatter(
        X_vis[y_train_enc == label, 0],
        X_vis[y_train_enc == label, 1],
        label=le.inverse_transform([label])[0],
        alpha=0.7
    )

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA (2D) Visualization of RNA-Seq Samples")
plt.legend()
plt.tight_layout()
plt.savefig("results/pca_2d_visualization.png")
plt.close()
