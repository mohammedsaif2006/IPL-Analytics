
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
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "processed" / "match_features_engineered.csv"
MODEL_PATH = ROOT / "models" / "hybrid_voting" / "hybrid_dt_knn.joblib"
RESULT_DIR = ROOT / "results" / "hybrid_voting"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "team1_won"
DATE_COLUMN = "match_date"

print("=" * 65)
print("HYBRID DT + KNN THRESHOLD OPTIMIZATION")
print("=" * 65)

# ---------------------------------------------------------
# 1. LOAD DATA AND SAVED HYBRID ARTIFACT
# ---------------------------------------------------------

df = pd.read_csv(DATA_PATH, parse_dates=[DATE_COLUMN])
df = df.sort_values(DATE_COLUMN).reset_index(drop=True)

artifact = joblib.load(MODEL_PATH)

features = artifact["features"]
tree = artifact["decision_tree"]
knn = artifact["knn"]

tree_weight = artifact["tree_weight"]
knn_weight = artifact["knn_weight"]

print("\n[1] Loaded dataset and hybrid artifact")
print(f"Dataset rows: {len(df)}")
print(f"Features: {len(features)}")
print(f"Voting: {artifact['voting']}")
print(f"Tree weight: {tree_weight}")
print(f"KNN weight: {knn_weight}")

missing = [feature for feature in features if feature not in df.columns]
if missing:
    raise ValueError(f"Missing model features: {missing}")

X = df[features].copy()
y = df[TARGET].astype(int).copy()

# ---------------------------------------------------------
# 2. RECREATE EXACT CHRONOLOGICAL SPLIT
# ---------------------------------------------------------

test_start = df["match_date"].iloc[int(len(df) * 0.80)]

development = df[df["match_date"] < test_start].copy()
test = df[df["match_date"] >= test_start].copy()

validation_start = development["match_date"].iloc[
    int(len(development) * 0.80)
]

train = development[
    development["match_date"] < validation_start
].copy()

validation = development[
    development["match_date"] >= validation_start
].copy()

if (len(train), len(validation), len(test)) != (697, 175, 218):
    raise ValueError(
        "Split mismatch. Expected 697/175/218, got "
        f"{len(train)}/{len(validation)}/{len(test)}"
    )

X_train = train[features]
y_train = train[TARGET].astype(int)

X_val = validation[features]
y_val = validation[TARGET].astype(int)

X_test = test[features]
y_test = test[TARGET].astype(int)

print("\n[2] Chronological split")
print(f"Training: {len(train)}")
print(f"Validation: {len(validation)}")
print(f"Test: {len(test)}")
print(f"Validation period: {validation['match_date'].min().date()} "
      f"to {validation['match_date'].max().date()}")
print(f"Test period: {test['match_date'].min().date()} "
      f"to {test['match_date'].max().date()}")

# ---------------------------------------------------------
# 3. TRAIN VALIDATION-ONLY MODELS
# ---------------------------------------------------------

print("\n[3] Fitting models on training data only...")

# Extract selected hyperparameters from the saved metadata.
metadata_path = (
    ROOT / "models" / "hybrid_voting" / "hybrid_voting_metadata.json"
)

with open(metadata_path, "r") as file:
    metadata = json.load(file)

dt_params = metadata["decision_tree_parameters"]
knn_params = metadata["knn_parameters"]

# Rebuild the same model types using saved configurations.
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# The saved individual model artifacts contain the original
# preprocessing pipelines. Reuse their preprocessing structure.
# Refit only on the training period to generate validation scores.

dt_validation_model = joblib.load(
    ROOT / "models" / "hybrid_voting" / "decision_tree.joblib"
)

knn_validation_model = joblib.load(
    ROOT / "models" / "hybrid_voting" / "knn.joblib"
)

# These saved individual models were trained on development data.
# They must not be used for validation threshold selection.
# Build fresh estimators from the saved parameters instead.

dt_validation_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", DecisionTreeClassifier(
        max_depth=dt_params["max_depth"],
        min_samples_leaf=dt_params["min_samples_leaf"],
        min_samples_split=dt_params["min_samples_split"],
        class_weight=dt_params["class_weight"],
        random_state=42,
    )),
])

knn_validation_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", KNeighborsClassifier(
        n_neighbors=knn_params["n_neighbors"],
        weights=knn_params["weights"],
        metric=knn_params["metric"],
        p=knn_params["p"],
    )),
])

dt_validation_model.fit(X_train, y_train)
knn_validation_model.fit(X_train, y_train)

# ---------------------------------------------------------
# 4. VALIDATION HYBRID PROBABILITIES
# ---------------------------------------------------------

print("\n[4] Calculating validation probabilities...")

dt_val_prob = dt_validation_model.predict_proba(X_val)[:, 1]
knn_val_prob = knn_validation_model.predict_proba(X_val)[:, 1]

hybrid_val_prob = (
    tree_weight * dt_val_prob + knn_weight * knn_val_prob
) / (tree_weight + knn_weight)

# ---------------------------------------------------------
# 5. THRESHOLD SWEEP ON VALIDATION ONLY
# ---------------------------------------------------------

print("\n[5] Evaluating thresholds on validation data...")

thresholds = np.arange(0.30, 0.701, 0.01)

rows = []

for threshold in thresholds:
    predictions = (hybrid_val_prob >= threshold).astype(int)

    rows.append({
        "threshold": round(float(threshold), 2),
        "accuracy": accuracy_score(y_val, predictions),
        "balanced_accuracy": balanced_accuracy_score(y_val, predictions),
        "precision": precision_score(y_val, predictions, zero_division=0),
        "recall": recall_score(y_val, predictions, zero_division=0),
        "f1_score": f1_score(y_val, predictions, zero_division=0),
    })

threshold_results = pd.DataFrame(rows)

threshold_results.to_csv(
    RESULT_DIR / "hybrid_validation_threshold_sweep.csv",
    index=False,
)

# Highest balanced accuracy; use F1 as tie-breaker.
best_row = threshold_results.sort_values(
    ["balanced_accuracy", "f1_score", "threshold"],
    ascending=[False, False, True],
).iloc[0]

best_threshold = float(best_row["threshold"])

print("\nBest validation threshold:")
print(best_row.to_string())

print(f"\nSelected threshold: {best_threshold:.2f}")

# ---------------------------------------------------------
# 6. COMPARE VALIDATION DT AND HYBRID
# ---------------------------------------------------------

dt_val_pred = dt_val_prob >= 0.50
hybrid_val_pred = hybrid_val_prob >= best_threshold

validation_comparison = pd.DataFrame([
    {
        "model": "Decision Tree (0.50)",
        "threshold": 0.50,
        "accuracy": accuracy_score(y_val, dt_val_pred),
        "balanced_accuracy": balanced_accuracy_score(y_val, dt_val_pred),
        "precision": precision_score(y_val, dt_val_pred, zero_division=0),
        "recall": recall_score(y_val, dt_val_pred, zero_division=0),
        "f1_score": f1_score(y_val, dt_val_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_val, dt_val_prob),
    },
    {
        "model": "Hybrid DT + KNN",
        "threshold": best_threshold,
        "accuracy": accuracy_score(y_val, hybrid_val_pred),
        "balanced_accuracy": balanced_accuracy_score(y_val, hybrid_val_pred),
        "precision": precision_score(y_val, hybrid_val_pred, zero_division=0),
        "recall": recall_score(y_val, hybrid_val_pred, zero_division=0),
        "f1_score": f1_score(y_val, hybrid_val_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_val, hybrid_val_prob),
    },
])

validation_comparison.to_csv(
    RESULT_DIR / "hybrid_validation_threshold_comparison.csv",
    index=False,
)

print("\nValidation comparison:")
print(validation_comparison.to_string(index=False))

# ---------------------------------------------------------
# 7. FINAL RETROSPECTIVE TEST EVALUATION
# ---------------------------------------------------------

print("\n[7] Applying selected threshold to retrospective test...")

# The final saved hybrid models were trained on development data.
# This is appropriate for final test evaluation after threshold selection.
final_dt = artifact["decision_tree"]
final_knn = artifact["knn"]

dt_test_prob = final_dt.predict_proba(X_test)[:, 1]
knn_test_prob = final_knn.predict_proba(X_test)[:, 1]

hybrid_test_prob = (
    tree_weight * dt_test_prob + knn_weight * knn_test_prob
) / (tree_weight + knn_weight)

hybrid_test_pred = (
    hybrid_test_prob >= best_threshold
).astype(int)

dt_test_pred = (dt_test_prob >= 0.50).astype(int)

test_comparison = pd.DataFrame([
    {
        "model": "Decision Tree (0.50)",
        "threshold": 0.50,
        "accuracy": accuracy_score(y_test, dt_test_pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, dt_test_pred),
        "precision": precision_score(y_test, dt_test_pred, zero_division=0),
        "recall": recall_score(y_test, dt_test_pred, zero_division=0),
        "f1_score": f1_score(y_test, dt_test_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, dt_test_prob),
    },
    {
        "model": "Hybrid DT + KNN (validation-selected threshold)",
        "threshold": best_threshold,
        "accuracy": accuracy_score(y_test, hybrid_test_pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, hybrid_test_pred),
        "precision": precision_score(y_test, hybrid_test_pred, zero_division=0),
        "recall": recall_score(y_test, hybrid_test_pred, zero_division=0),
        "f1_score": f1_score(y_test, hybrid_test_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, hybrid_test_prob),
    },
])

test_comparison.to_csv(
    RESULT_DIR / "hybrid_threshold_retrospective_test.csv",
    index=False,
)

print("\nRetrospective test comparison:")
print(test_comparison.to_string(index=False))

# ---------------------------------------------------------
# 8. SAVE SELECTED THRESHOLD SEPARATELY
# ---------------------------------------------------------

threshold_metadata = {
    "selected_threshold": best_threshold,
    "selection_metric": "validation_balanced_accuracy",
    "tie_breaker": "validation_f1_score",
    "validation_records": len(validation),
    "test_records": len(test),
    "test_used_for_threshold_selection": False,
    "voting": artifact["voting"],
    "tree_weight": tree_weight,
    "knn_weight": knn_weight,
    "evaluation_type": "retrospective",
}

with open(
    RESULT_DIR / "hybrid_threshold_metadata.json", "w"
) as file:
    json.dump(threshold_metadata, file, indent=4)

print("\n" + "=" * 65)
print("THRESHOLD OPTIMIZATION COMPLETED")
print("=" * 65)

print(f"Selected threshold: {best_threshold:.2f}")
print("\nSaved:")
print("- hybrid_validation_threshold_sweep.csv")
print("- hybrid_validation_threshold_comparison.csv")
print("- hybrid_threshold_retrospective_test.csv")
print("- hybrid_threshold_metadata.json")
print(f"\nOutput folder: {RESULT_DIR}")
