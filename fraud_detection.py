import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score
)

from pyod.models.auto_encoder import AutoEncoder


# ----------------------------
# 1) Load data
# ----------------------------
PATH_TO_CREDITCARD_CSV = "creditcard.csv"  # update this
df = pd.read_csv(PATH_TO_CREDITCARD_CSV)

# Basic sanity checks
assert "Class" in df.columns, "Expected 'Class' column not found."
y = df["Class"].astype(int).values
X = df.drop(columns=["Class"])

# ----------------------------
# 2) Train/test split
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Train only on normal (Class=0)
X_train_normal = X_train[y_train == 0].copy()

# ----------------------------
# 3) Scale features
# ----------------------------
scaler = RobustScaler()
X_train_normal_scaled = scaler.fit_transform(X_train_normal)
X_test_scaled = scaler.transform(X_test)

# ----------------------------
# 4) Fit PyOD AutoEncoder
# ----------------------------
# contamination ~ expected fraud rate in the population.
# For this dataset it's around 492/284807 ≈ 0.0017, but you can tune it.
contamination = 0.0017

clf = AutoEncoder(
    hidden_neuron_list=[32, 16, 16, 32],
    epoch_num=30,          # <-- changed from epochs
    batch_size=256,
    dropout_rate=0.2,
    preprocessing=False,
    contamination=0.0017,
    random_state=42,
    verbose=1
)

clf.fit(X_train_normal_scaled)

# ----------------------------
# 5) Score + predict
# ----------------------------
# Outlier scores: higher = more anomalous
test_scores = clf.decision_function(X_test_scaled)

# PyOD prediction: 1 = outlier, 0 = inlier
y_pred_outlier = clf.predict(X_test_scaled)
# Convert to "fraud=1" prediction format
y_pred = y_pred_outlier.astype(int)



# ----------------------------
# 6) Evaluation
# ----------------------------
print("Confusion Matrix [ [TN FP] [FN TP] ]")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report")
print(classification_report(y_test, y_pred, digits=4))

# PR-AUC (Average Precision) – very useful for imbalanced fraud data
pr_auc = average_precision_score(y_test, test_scores)
print(f"PR-AUC (Average Precision): {pr_auc:.6f}")

# ROC-AUC (optional; can look optimistic on imbalanced sets)
roc_auc = roc_auc_score(y_test, test_scores)
print(f"ROC-AUC: {roc_auc:.6f}")

# Optional: pick a custom threshold (e.g., top 0.17% most anomalous)
percentile = 99.83  # approx 0.17% flagged as anomalies
threshold = np.percentile(test_scores, percentile)
y_pred_custom = (test_scores >= threshold).astype(int)

print("\nCustom-threshold Confusion Matrix")
print(confusion_matrix(y_test, y_pred_custom))

y_pred = clf.labels_
y_scores = clf.decision_scores_

plt.rcParams["figure.figsize"] = (15,8)
plt.plot(y_scores);
plt.axhline(y=clf.threshold_, c='r', ls='dotted', label='threshold');
plt.xlabel('Instances')
plt.ylabel('Anomaly Scores')
plt.title('Anomaly Scores with Auto-Calculated Threshold');
plt.show()

# Modify the threshold and view the new distribution. Red horizontal line represents the manually changed threshold.

threshold = 50
plt.rcParams["figure.figsize"] = (15,8)
plt.plot(y_scores, color="green");
plt.axhline(y=threshold, c='r', ls='dotted', label='threshold');
plt.xlabel('Instances')
plt.ylabel('Anomaly Scores')
plt.title('Anomaly Scores with Modified Threshold');
plt.show()

# View loss history
scores = clf.decision_function(X_test_scaled)

plt.figure()
plt.hist(scores[y_test == 0], bins=100, alpha=0.7, label="Normal (Class=0)")
plt.hist(scores[y_test == 1], bins=100, alpha=0.7, label="Fraud (Class=1)")
plt.title("Anomaly Scores: Normal vs Fraud")
plt.xlabel("Anomaly score")
plt.ylabel("Count")
plt.legend()
plt.show()

