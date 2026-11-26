
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "processed" / "match_features_engineered.csv"
MODEL_DIR = ROOT / "models" / "hybrid_voting"
RESULT_DIR = ROOT / "results" / "hybrid_voting"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "team1_won"
DATE_COLUMN = "match_date"

EXCLUDED_COLUMNS = {
    "match_id",
    "match_date",
    TARGET,
    "winner",
    "team1",
    "team2",
    "venue",
    "city",
    "player_of_match",
    "umpire1",
    "umpire2",
    "result",
    "result_margin",
    "eliminator",
    "method",
}

print("=" * 65)
print("HYBRID DECISION TREE + KNN CONTRIBUTION ANALYSIS")
print("=" * 65)

# ---------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------

print("\n[1] Loading dataset...")

df = pd.read_csv(DATA_PATH, parse_dates=[DATE_COLUMN])
df = df.sort_values(DATE_COLUMN).reset_index(drop=True)

if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' not found.")

# Match the numeric feature selection used by the voting experiment.
feature_columns = [
    col for col in df.select_dtypes(include=[np.number]).columns
    if col not in EXCLUDED_COLUMNS
]

X = df[feature_columns].copy()
y = df[TARGET].astype(int).copy()

print(f"Dataset shape: {df.shape}")
print(f"Number of numeric features: {len(feature_columns)}")
print(f"Features: {feature_columns}")

# ---------------------------------------------------------
# 2. RECREATE CHRONOLOGICAL SPLIT
# ---------------------------------------------------------

print("\n[2] Recreating chronological split...")

n = len(df)

train_end = int(n * 0.64)
validation_end = int(n * 0.80)

X_train = X.iloc[:train_end]
X_val = X.iloc[train_end:validation_end]
X_test = X.iloc[validation_end:]

y_train = y.iloc[:train_end]
y_val = y.iloc[train_end:validation_end]
y_test = y.iloc[validation_end:]

# The previous experiment used 697 / 175 / 218.
# Stop rather than silently analysing a different split.
if (len(X_train), len(X_val), len(X_test)) != (697, 175, 218):
    raise ValueError(
        "Recreated split does not match the saved experiment. "
        f"Got {len(X_train)}/{len(X_val)}/{len(X_test)}. "
        "Check dataset rows and split settings."
    )

print(f"Training:   {len(X_train)}")
print(f"Validation: {len(X_val)}")
print(f"Test:       {len(X_test)}")
print(f"Test dates: {df.iloc[validation_end][DATE_COLUMN].date()} "
      f"to {df.iloc[-1][DATE_COLUMN].date()}")

# ---------------------------------------------------------
# 3. LOAD SAVED MODELS
# ---------------------------------------------------------

print("\n[3] Loading saved models...")

dt_path = MODEL_DIR / "decision_tree.joblib"
knn_path = MODEL_DIR / "knn.joblib"
hybrid_path = MODEL_DIR / "hybrid_dt_knn.joblib"

for path in [dt_path, knn_path, hybrid_path]:
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

dt_model = joblib.load(dt_path)
knn_model = joblib.load(knn_path)

hybrid_artifact = joblib.load(hybrid_path)

hybrid_dt = hybrid_artifact["decision_tree"]
hybrid_knn = hybrid_artifact["knn"]
tree_weight = hybrid_artifact["tree_weight"]
knn_weight = hybrid_artifact["knn_weight"]
hybrid_threshold = hybrid_artifact["threshold"]

print("Decision Tree loaded.")
print("KNN loaded.")
print("Hybrid dictionary loaded.")
print(f"Voting method: {hybrid_artifact['voting']}")
print(f"Tree weight: {tree_weight}")
print(f"KNN weight: {knn_weight}")
print(f"Hybrid threshold: {hybrid_threshold}")
print("Decision Tree loaded.")
print("KNN loaded.")
print("Hybrid model loaded.")

# ---------------------------------------------------------
# 4. GENERATE TEST PREDICTIONS
# ---------------------------------------------------------

print("\n[4] Generating test predictions...")

dt_pred = dt_model.predict(X_test)
knn_pred = knn_model.predict(X_test)
dt_prob = dt_model.predict_proba(X_test)[:, 1]
knn_prob = knn_model.predict_proba(X_test)[:, 1]

hybrid_prob = (
    tree_weight * hybrid_dt.predict_proba(X_test)[:, 1]
    + knn_weight * hybrid_knn.predict_proba(X_test)[:, 1]
) / (tree_weight + knn_weight)

hybrid_pred = (hybrid_prob >= hybrid_threshold).astype(int)

actual = y_test.to_numpy()

# ---------------------------------------------------------
# 5. MODEL AGREEMENT ANALYSIS
# ---------------------------------------------------------

print("\n" + "=" * 65)
print("MODEL AGREEMENT ANALYSIS")
print("=" * 65)

agreement = dt_pred == knn_pred
disagreement = ~agreement

print(f"\nTotal test matches: {len(actual)}")
print(f"Agreement count: {agreement.sum()}")
print(f"Disagreement count: {disagreement.sum()}")
print(f"Agreement percentage: {agreement.mean() * 100:.2f}%")
print(f"Disagreement percentage: {disagreement.mean() * 100:.2f}%")

# ---------------------------------------------------------
# 6. CORRECT / INCORRECT CONTRIBUTION
# ---------------------------------------------------------

dt_correct = dt_pred == actual
knn_correct = knn_pred == actual

both_correct = dt_correct & knn_correct
both_wrong = ~dt_correct & ~knn_correct
knn_only_correct = ~dt_correct & knn_correct
dt_only_correct = dt_correct & ~knn_correct

print("\n" + "=" * 65)
print("CORRECT PREDICTION CONTRIBUTION")
print("=" * 65)

print(f"\nBoth models correct: {both_correct.sum()}")
print(f"Both models wrong: {both_wrong.sum()}")
print(f"KNN correct, DT wrong: {knn_only_correct.sum()}")
print(f"DT correct, KNN wrong: {dt_only_correct.sum()}")

# ---------------------------------------------------------
# 7. HYBRID VS DECISION TREE
# ---------------------------------------------------------

print("\n" + "=" * 65)
print("HYBRID VS DECISION TREE")
print("=" * 65)

hybrid_diff = hybrid_pred != dt_pred

print(f"\nHybrid predictions different from DT: {hybrid_diff.sum()}")
print(f"Hybrid predictions identical to DT: {(~hybrid_diff).sum()}")

if hybrid_diff.any():
    hybrid_only_correct = (hybrid_pred == actual) & (dt_pred != actual)
    dt_only_correct_vs_hybrid = (dt_pred == actual) & (hybrid_pred != actual)

    print(f"Hybrid correct where DT wrong: {hybrid_only_correct.sum()}")
    print(f"DT correct where hybrid wrong: {dt_only_correct_vs_hybrid.sum()}")
else:
    print("The hybrid makes exactly the same class predictions as DT.")

# ---------------------------------------------------------
# 8. METRIC COMPARISON
# ---------------------------------------------------------

def calculate_metrics(name, predictions, probabilities):
    return {
        "Model": name,
        "Accuracy": accuracy_score(actual, predictions),
        "Balanced Accuracy": balanced_accuracy_score(actual, predictions),
        "Precision": precision_score(actual, predictions, zero_division=0),
        "Recall": recall_score(actual, predictions, zero_division=0),
        "F1 Score": f1_score(actual, predictions, zero_division=0),
        "ROC-AUC": roc_auc_score(actual, probabilities),
    }


metrics = pd.DataFrame([
    calculate_metrics("Decision Tree", dt_pred, dt_prob),
    calculate_metrics("KNN", knn_pred, knn_prob),
    calculate_metrics("Hybrid DT + KNN", hybrid_pred, hybrid_prob),
])

print("\n" + "=" * 65)
print("TEST METRIC COMPARISON")
print("=" * 65)

print(metrics.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

metrics.to_csv(RESULT_DIR / "hybrid_contribution_metrics.csv", index=False)

# ---------------------------------------------------------
# 9. SAVE MATCH-LEVEL ANALYSIS
# ---------------------------------------------------------

analysis = pd.DataFrame({
    "match_id": df.iloc[validation_end:]["match_id"].to_numpy(),
    "match_date": df.iloc[validation_end:][DATE_COLUMN].to_numpy(),
    "actual": actual,
    "decision_tree_prediction": dt_pred,
    "knn_prediction": knn_pred,
    "hybrid_prediction": hybrid_pred,
    "decision_tree_probability": dt_prob,
    "knn_probability": knn_prob,
    "hybrid_probability": hybrid_prob,
    "models_agree": agreement,
    "decision_tree_correct": dt_correct,
    "knn_correct": knn_correct,
    "hybrid_correct": hybrid_pred == actual,
})

analysis.to_csv(
    RESULT_DIR / "hybrid_match_level_analysis.csv",
    index=False
)

# ---------------------------------------------------------
# 10. CONFUSION MATRICES
# ---------------------------------------------------------

for name, predictions in [
    ("decision_tree", dt_pred),
    ("knn", knn_pred),
    ("hybrid", hybrid_pred),
]:
    matrix = confusion_matrix(actual, predictions, labels=[0, 1])

    matrix_df = pd.DataFrame(
        matrix,
        index=["Actual 0", "Actual 1"],
        columns=["Predicted 0", "Predicted 1"],
    )

    matrix_df.to_csv(
        RESULT_DIR / f"{name}_contribution_confusion_matrix.csv"
    )

# ---------------------------------------------------------
# 11. SUMMARY
# ---------------------------------------------------------

summary = {
    "dataset_rows": int(len(df)),
    "numeric_feature_count": int(len(feature_columns)),
    "feature_columns": feature_columns,
    "train_rows": int(len(X_train)),
    "validation_rows": int(len(X_val)),
    "test_rows": int(len(X_test)),
    "agreement_count": int(agreement.sum()),
    "disagreement_count": int(disagreement.sum()),
    "agreement_percentage": round(float(agreement.mean() * 100), 2),
    "both_correct": int(both_correct.sum()),
    "both_wrong": int(both_wrong.sum()),
    "knn_correct_dt_wrong": int(knn_only_correct.sum()),
    "dt_correct_knn_wrong": int(dt_only_correct.sum()),
    "hybrid_different_from_dt": int(hybrid_diff.sum()),
}

with open(RESULT_DIR / "hybrid_contribution_summary.json", "w") as file:
    json.dump(summary, file, indent=4)

print("\n" + "=" * 65)
print("ANALYSIS COMPLETED")
print("=" * 65)

print("\nSaved files:")
print("- hybrid_contribution_metrics.csv")
print("- hybrid_match_level_analysis.csv")
print("- hybrid_contribution_summary.json")
print("- Model contribution confusion matrix CSV files")

print(f"\nOutput folder: {RESULT_DIR}")
print("\nNext: inspect the contribution counts and metric comparison.")
