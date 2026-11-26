
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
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
POST_METADATA_PATH = (
    ROOT / "models" / "hybrid_voting" / "hybrid_voting_metadata.json"
)

MODEL_DIR = ROOT / "models" / "pre_toss_hybrid"
RESULT_DIR = ROOT / "results" / "pre_toss_hybrid"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "team1_won"
DATE_COLUMN = "match_date"

RANDOM_STATE = 42

print("=" * 70)
print("PRE-TOSS DECISION TREE + KNN HYBRID EXPERIMENT")
print("=" * 70)

# ---------------------------------------------------------
# 1. LOAD DATA AND ORIGINAL FEATURE CONFIGURATION
# ---------------------------------------------------------

print("\n[1] Loading dataset and experiment configuration...")

df = pd.read_csv(DATA_PATH, parse_dates=[DATE_COLUMN])
df = df.sort_values(DATE_COLUMN).reset_index(drop=True)

with open(POST_METADATA_PATH, "r") as file:
    post_metadata = json.load(file)

post_features = post_metadata["features"]

# Exclude information that is only known after the toss.
# Also exclude any other toss-related columns if present.
toss_features = [
    col for col in post_features
    if "toss" in col.lower()
]

features = [
    col for col in post_features
    if col not in toss_features
]

missing = [col for col in features if col not in df.columns]
if missing:
    raise ValueError(f"Missing features: {missing}")

if TARGET not in df.columns:
    raise ValueError(f"Target '{TARGET}' not found.")

X = df[features].copy()
y = df[TARGET].astype(int).copy()

print(f"Dataset rows: {len(df)}")
print(f"Original features: {len(post_features)}")
print(f"Pre-toss features: {len(features)}")
print(f"Excluded toss features: {toss_features}")

# ---------------------------------------------------------
# 2. RECREATE THE SAME CHRONOLOGICAL SPLIT
# ---------------------------------------------------------

print("\n[2] Creating chronological train/validation/test split...")

test_start_index = int(len(df) * 0.80)
test_start_date = df.iloc[test_start_index][DATE_COLUMN]

development = df[df[DATE_COLUMN] < test_start_date].copy()
test = df[df[DATE_COLUMN] >= test_start_date].copy()

validation_start_index = int(len(development) * 0.80)
validation_start_date = development.iloc[
    validation_start_index
][DATE_COLUMN]

train = development[
    development[DATE_COLUMN] < validation_start_date
].copy()

validation = development[
    development[DATE_COLUMN] >= validation_start_date
].copy()

if (len(train), len(validation), len(test)) != (697, 175, 218):
    raise ValueError(
        "Unexpected split. Expected 697/175/218, got "
        f"{len(train)}/{len(validation)}/{len(test)}"
    )

X_train = train[features]
y_train = train[TARGET].astype(int)

X_val = validation[features]
y_val = validation[TARGET].astype(int)

X_test = test[features]
y_test = test[TARGET].astype(int)

print(f"Training: {len(train)}")
print(f"Validation: {len(validation)}")
print(f"Test: {len(test)}")

print(
    f"Training dates: {train[DATE_COLUMN].min().date()} "
    f"to {train[DATE_COLUMN].max().date()}"
)
print(
    f"Validation dates: {validation[DATE_COLUMN].min().date()} "
    f"to {validation[DATE_COLUMN].max().date()}"
)
print(
    f"Test dates: {test[DATE_COLUMN].min().date()} "
    f"to {test[DATE_COLUMN].max().date()}"
)

# ---------------------------------------------------------
# 3. BUILD MODELS USING SELECTED CONFIGURATION
# ---------------------------------------------------------

print("\n[3] Building pre-toss models...")

dt_params = post_metadata["decision_tree_parameters"]
knn_params = post_metadata["knn_parameters"]

dt_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", DecisionTreeClassifier(
        max_depth=dt_params["max_depth"],
        min_samples_leaf=dt_params["min_samples_leaf"],
        min_samples_split=dt_params["min_samples_split"],
        class_weight=dt_params["class_weight"],
        random_state=RANDOM_STATE,
    )),
])

knn_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", KNeighborsClassifier(
        n_neighbors=knn_params["n_neighbors"],
        weights=knn_params["weights"],
        metric=knn_params["metric"],
        p=knn_params["p"],
    )),
])

# ---------------------------------------------------------
# 4. FIT ON TRAINING DATA
# ---------------------------------------------------------

print("\n[4] Training Decision Tree and KNN...")

dt_model.fit(X_train, y_train)
knn_model.fit(X_train, y_train)

# ---------------------------------------------------------
# 5. SELECT HYBRID THRESHOLD ON VALIDATION ONLY
# ---------------------------------------------------------

print("\n[5] Selecting hybrid threshold on validation data...")

dt_val_prob = dt_model.predict_proba(X_val)[:, 1]
knn_val_prob = knn_model.predict_proba(X_val)[:, 1]

# Use the same 3:1 soft-voting ratio as the post-toss experiment.
tree_weight = 3
knn_weight = 1

hybrid_val_prob = (
    tree_weight * dt_val_prob + knn_weight * knn_val_prob
) / (tree_weight + knn_weight)

threshold_rows = []

for threshold in np.arange(0.30, 0.701, 0.01):
    pred = (hybrid_val_prob >= threshold).astype(int)

    threshold_rows.append({
        "threshold": round(float(threshold), 2),
        "accuracy": accuracy_score(y_val, pred),
        "balanced_accuracy": balanced_accuracy_score(y_val, pred),
        "precision": precision_score(y_val, pred, zero_division=0),
        "recall": recall_score(y_val, pred, zero_division=0),
        "f1_score": f1_score(y_val, pred, zero_division=0),
    })

threshold_df = pd.DataFrame(threshold_rows)

threshold_df.to_csv(
    RESULT_DIR / "pre_toss_validation_threshold_sweep.csv",
    index=False,
)

best_row = threshold_df.sort_values(
    ["balanced_accuracy", "f1_score", "threshold"],
    ascending=[False, False, True],
).iloc[0]

best_threshold = float(best_row["threshold"])

print("\nSelected validation threshold:")
print(best_row.to_string())
print(f"\nSelected threshold: {best_threshold:.2f}")

# ---------------------------------------------------------
# 6. VALIDATION COMPARISON
# ---------------------------------------------------------

dt_val_pred = (dt_val_prob >= 0.50).astype(int)
knn_val_pred = (knn_val_prob >= 0.50).astype(int)
hybrid_val_pred = (hybrid_val_prob >= best_threshold).astype(int)

def get_metrics(name, actual, prediction, probability, threshold):
    return {
        "model": name,
        "threshold": threshold,
        "accuracy": accuracy_score(actual, prediction),
        "balanced_accuracy": balanced_accuracy_score(actual, prediction),
        "precision": precision_score(actual, prediction, zero_division=0),
        "recall": recall_score(actual, prediction, zero_division=0),
        "f1_score": f1_score(actual, prediction, zero_division=0),
        "roc_auc": roc_auc_score(actual, probability),
    }

validation_metrics = pd.DataFrame([
    get_metrics(
        "Pre-toss Decision Tree",
        y_val, dt_val_pred, dt_val_prob, 0.50
    ),
    get_metrics(
        "Pre-toss KNN",
        y_val, knn_val_pred, knn_val_prob, 0.50
    ),
    get_metrics(
        "Pre-toss Hybrid DT + KNN",
        y_val, hybrid_val_pred, hybrid_val_prob, best_threshold
    ),
])

validation_metrics.to_csv(
    RESULT_DIR / "pre_toss_validation_metrics.csv",
    index=False,
)

print("\nValidation model comparison:")
print(validation_metrics.to_string(index=False))

# ---------------------------------------------------------
# 7. REFIT ON DEVELOPMENT DATA
# ---------------------------------------------------------

print("\n[7] Refitting models on training + validation data...")

final_dt = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", DecisionTreeClassifier(
        max_depth=dt_params["max_depth"],
        min_samples_leaf=dt_params["min_samples_leaf"],
        min_samples_split=dt_params["min_samples_split"],
        class_weight=dt_params["class_weight"],
        random_state=RANDOM_STATE,
    )),
])

final_knn = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", KNeighborsClassifier(
        n_neighbors=knn_params["n_neighbors"],
        weights=knn_params["weights"],
        metric=knn_params["metric"],
        p=knn_params["p"],
    )),
])

X_development = development[features]
y_development = development[TARGET].astype(int)

final_dt.fit(X_development, y_development)
final_knn.fit(X_development, y_development)

# ---------------------------------------------------------
# 8. FINAL RETROSPECTIVE TEST EVALUATION
# ---------------------------------------------------------

print("\n[8] Evaluating once on retrospective test data...")

dt_test_prob = final_dt.predict_proba(X_test)[:, 1]
knn_test_prob = final_knn.predict_proba(X_test)[:, 1]

hybrid_test_prob = (
    tree_weight * dt_test_prob + knn_weight * knn_test_prob
) / (tree_weight + knn_weight)

dt_test_pred = (dt_test_prob >= 0.50).astype(int)
knn_test_pred = (knn_test_prob >= 0.50).astype(int)
hybrid_test_pred = (
    hybrid_test_prob >= best_threshold
).astype(int)

test_metrics = pd.DataFrame([
    get_metrics(
        "Pre-toss Decision Tree",
        y_test, dt_test_pred, dt_test_prob, 0.50
    ),
    get_metrics(
        "Pre-toss KNN",
        y_test, knn_test_pred, knn_test_prob, 0.50
    ),
    get_metrics(
        "Pre-toss Hybrid DT + KNN",
        y_test, hybrid_test_pred, hybrid_test_prob, best_threshold
    ),
])

test_metrics.to_csv(
    RESULT_DIR / "pre_toss_retrospective_test_metrics.csv",
    index=False,
)

print("\nRetrospective test comparison:")
print(test_metrics.to_string(index=False))

# ---------------------------------------------------------
# 9. SAVE MATCH-LEVEL TEST PREDICTIONS
# ---------------------------------------------------------

match_analysis = pd.DataFrame({
    "match_id": test["match_id"].to_numpy(),
    "match_date": test[DATE_COLUMN].to_numpy(),
    "actual": y_test.to_numpy(),
    "decision_tree_prediction": dt_test_pred,
    "knn_prediction": knn_test_pred,
    "hybrid_prediction": hybrid_test_pred,
    "decision_tree_probability": dt_test_prob,
    "knn_probability": knn_test_prob,
    "hybrid_probability": hybrid_test_prob,
    "models_agree": dt_test_pred == knn_test_pred,
})

match_analysis.to_csv(
    RESULT_DIR / "pre_toss_test_match_predictions.csv",
    index=False,
)

# ---------------------------------------------------------
# 10. SAVE MODELS AND METADATA
# ---------------------------------------------------------

print("\n[10] Saving pre-toss models...")

joblib.dump(final_dt, MODEL_DIR / "pre_toss_decision_tree.joblib")
joblib.dump(final_knn, MODEL_DIR / "pre_toss_knn.joblib")

hybrid_artifact = {
    "decision_tree": final_dt,
    "knn": final_knn,
    "voting": "soft",
    "tree_weight": tree_weight,
    "knn_weight": knn_weight,
    "threshold": best_threshold,
    "features": features,
    "prediction_stage": "pre-toss",
}

joblib.dump(
    hybrid_artifact,
    MODEL_DIR / "pre_toss_hybrid_dt_knn.joblib",
)

metadata = {
    "experiment": "Pre-toss Decision Tree + KNN Hybrid",
    "dataset": str(DATA_PATH.relative_to(ROOT)),
    "target": TARGET,
    "features": features,
    "feature_count": len(features),
    "excluded_toss_features": toss_features,
    "training_records": len(train),
    "validation_records": len(validation),
    "test_records": len(test),
    "training_end_date": str(train[DATE_COLUMN].max().date()),
    "validation_start_date": str(validation[DATE_COLUMN].min().date()),
    "validation_end_date": str(validation[DATE_COLUMN].max().date()),
    "test_start_date": str(test[DATE_COLUMN].min().date()),
    "test_end_date": str(test[DATE_COLUMN].max().date()),
    "decision_tree_parameters": dt_params,
    "knn_parameters": knn_params,
    "voting": "soft",
    "tree_weight": tree_weight,
    "knn_weight": knn_weight,
    "selected_threshold": best_threshold,
    "threshold_selection_metric": "validation_balanced_accuracy",
    "test_evaluation": "retrospective",
    "test_used_for_threshold_selection": False,
}

with open(MODEL_DIR / "pre_toss_hybrid_metadata.json", "w") as file:
    json.dump(metadata, file, indent=4)

# ---------------------------------------------------------
# 11. SAVE CONFUSION MATRICES
# ---------------------------------------------------------

for name, prediction in [
    ("decision_tree", dt_test_pred),
    ("knn", knn_test_pred),
    ("hybrid", hybrid_test_pred),
]:
    matrix = confusion_matrix(y_test, prediction, labels=[0, 1])

    pd.DataFrame(
        matrix,
        index=["Actual 0", "Actual 1"],
        columns=["Predicted 0", "Predicted 1"],
    ).to_csv(
        RESULT_DIR / f"pre_toss_{name}_confusion_matrix.csv"
    )

print("\n" + "=" * 70)
print("PRE-TOSS HYBRID EXPERIMENT COMPLETED")
print("=" * 70)

print(f"Pre-toss features: {len(features)}")
print(f"Excluded toss features: {toss_features}")
print(f"Selected threshold: {best_threshold:.2f}")

print("\nSaved model files:")
print("- pre_toss_decision_tree.joblib")
print("- pre_toss_knn.joblib")
print("- pre_toss_hybrid_dt_knn.joblib")
print("- pre_toss_hybrid_metadata.json")

print("\nSaved result files:")
print("- pre_toss_validation_threshold_sweep.csv")
print("- pre_toss_validation_metrics.csv")
print("- pre_toss_retrospective_test_metrics.csv")
print("- pre_toss_test_match_predictions.csv")
print("- Pre-toss confusion matrix CSV files")

print(f"\nModels: {MODEL_DIR}")
print(f"Results: {RESULT_DIR}")
