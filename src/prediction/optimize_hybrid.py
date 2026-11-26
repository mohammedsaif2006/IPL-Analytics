
"""
IPL Match Win Probability & Team Selection
Phase 6: Decision Tree + KNN Hybrid Optimization

- Chronological train / validation / test split
- Hyperparameter tuning for Decision Tree and KNN
- Soft voting with different weights
- Weighted hard voting
- Final test set remains untouched during optimization
"""

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

warnings.filterwarnings("ignore")

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "data" / "processed" / "match_features.csv"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TARGET = "team1_won"

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("\n" + "=" * 70)
print("IPL HYBRID MODEL OPTIMIZATION")
print("=" * 70)

if not DATA_FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

df = pd.read_csv(DATA_FILE)

df["match_date"] = pd.to_datetime(
    df["match_date"], errors="coerce"
)

df[TARGET] = pd.to_numeric(
    df[TARGET], errors="coerce"
)

df = df.dropna(
    subset=["match_date", TARGET]
).copy()

df[TARGET] = df[TARGET].astype(int)

df = df.sort_values(
    ["match_date", "match_id"]
).reset_index(drop=True)

print("Dataset:", df.shape)

# --------------------------------------------------
# 3. FEATURES
# --------------------------------------------------

numeric_features = [
    "team1_matches_before",
    "team2_matches_before",
    "team1_wins_before",
    "team2_wins_before",
    "team1_win_rate",
    "team2_win_rate",
    "team1_recent_wins",
    "team2_recent_wins",
    "team1_recent_win_rate",
    "team2_recent_win_rate",
    "h2h_matches_before",
    "team1_h2h_wins",
    "team2_h2h_wins",
    "team1_h2h_win_rate",
    "team2_h2h_win_rate",
    "team1_venue_matches",
    "team2_venue_matches",
    "team1_venue_win_rate",
    "team2_venue_win_rate",
]

categorical_features = [
    "team1",
    "team2",
    "venue",
    "season",
]

numeric_features = [
    c for c in numeric_features if c in df.columns
]

categorical_features = [
    c for c in categorical_features if c in df.columns
]

feature_columns = numeric_features + categorical_features

if not feature_columns:
    raise ValueError("No valid features found.")

X = df[feature_columns].copy()
y = df[TARGET].copy()

print("Features:", len(feature_columns))

# --------------------------------------------------
# 4. CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT
# --------------------------------------------------

# Final 20% of records reserved for the final test.
test_index = int(len(df) * 0.80)
test_start_date = df.loc[test_index, "match_date"]

development = df[
    df["match_date"] < test_start_date
].copy()

test = df[
    df["match_date"] >= test_start_date
].copy()

# Split development data chronologically.
# Keep all matches on the same date together.
validation_index = int(len(development) * 0.80)

validation_start_date = development.iloc[
    validation_index
]["match_date"]

train = development[
    development["match_date"] < validation_start_date
].copy()

validation = development[
    development["match_date"] >= validation_start_date
].copy()

if train.empty or validation.empty or test.empty:
    raise ValueError("One of the chronological splits is empty.")

for name, part in [
    ("Training", train),
    ("Validation", validation),
    ("Testing", test),
]:
    if part[TARGET].nunique() < 2:
        raise ValueError(f"{name} data must contain both classes.")

X_train = train[feature_columns]
y_train = train[TARGET]

X_val = validation[feature_columns]
y_val = validation[TARGET]

X_test = test[feature_columns]
y_test = test[TARGET]

# Verify that the periods do not overlap.
assert train["match_date"].max() < validation["match_date"].min()
assert validation["match_date"].max() < test["match_date"].min()

print("\nCHRONOLOGICAL DATA SPLIT")
print("-" * 50)

for name, part in [
    ("Training", train),
    ("Validation", validation),
    ("Testing", test),
]:
    print(
        f"{name:12} | Records: {len(part):4} | "
        f"{part['match_date'].min().date()} to "
        f"{part['match_date'].max().date()}"
    )

# --------------------------------------------------
# 5. PREPROCESSOR
# --------------------------------------------------

def create_preprocessor():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    transformers = []

    if numeric_features:
        transformers.append(
            ("numeric", numeric_pipeline, numeric_features)
        )

    if categorical_features:
        transformers.append(
            ("categorical", categorical_pipeline, categorical_features)
        )

    return ColumnTransformer(
        transformers=transformers
    )


def create_tree(params):

    return Pipeline([
        ("preprocessing", create_preprocessor()),
        ("classifier", DecisionTreeClassifier(
            **params,
            random_state=RANDOM_STATE
        )),
    ])


def create_knn(params):

    return Pipeline([
        ("preprocessing", create_preprocessor()),
        ("classifier", KNeighborsClassifier(**params)),
    ])


# --------------------------------------------------
# 6. METRIC FUNCTIONS
# --------------------------------------------------

def calculate_metrics(actual, predictions, scores):

    return {
        "accuracy": accuracy_score(actual, predictions),
        "precision": precision_score(
            actual, predictions, zero_division=0
        ),
        "recall": recall_score(
            actual, predictions, zero_division=0
        ),
        "f1_score": f1_score(
            actual, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(actual, scores),
    }


def validation_score(model, X_data, y_data):

    predictions = model.predict(X_data)
    probabilities = model.predict_proba(X_data)[:, 1]

    return calculate_metrics(
        y_data, predictions, probabilities
    )


# --------------------------------------------------
# 7. DECISION TREE OPTIMIZATION
# --------------------------------------------------

print("\n" + "=" * 70)
print("OPTIMIZING DECISION TREE")
print("=" * 70)

tree_candidates = []

tree_depths = [3, 4, 5, 6, 8, None]
leaf_values = [5, 10, 20]
split_values = [10, 20]
class_weights = [None, "balanced"]

tree_count = (
    len(tree_depths)
    * len(leaf_values)
    * len(split_values)
    * len(class_weights)
)

tree_number = 0

for depth in tree_depths:
    for leaf in leaf_values:
        for split in split_values:
            for weight in class_weights:

                tree_number += 1

                params = {
                    "max_depth": depth,
                    "min_samples_leaf": leaf,
                    "min_samples_split": split,
                    "class_weight": weight,
                }

                model = create_tree(params)
                model.fit(X_train, y_train)

                metrics = validation_score(
                    model, X_val, y_val
                )

                tree_candidates.append({
                    "model": model,
                    "params": params,
                    **metrics,
                })

                print(
                    f"Tree {tree_number}/{tree_count} | "
                    f"Accuracy: {metrics['accuracy']:.4f} | "
                    f"F1: {metrics['f1_score']:.4f}"
                )

# Accuracy is the primary objective.
# F1 and ROC-AUC break ties.
best_tree_result = max(
    tree_candidates,
    key=lambda r: (
        r["accuracy"],
        r["f1_score"],
        r["roc_auc"],
    )
)

best_tree_params = best_tree_result["params"]

print("\nBest Decision Tree parameters:")
print(best_tree_params)
print("Validation accuracy:", round(
    best_tree_result["accuracy"], 4
))

# --------------------------------------------------
# 8. KNN OPTIMIZATION
# --------------------------------------------------

print("\n" + "=" * 70)
print("OPTIMIZING KNN")
print("=" * 70)

knn_candidates = []

neighbor_values = [5, 9, 15, 21, 31]
weight_values = ["uniform", "distance"]
p_values = [1, 2]

knn_count = (
    len(neighbor_values)
    * len(weight_values)
    * len(p_values)
)

knn_number = 0

for neighbors in neighbor_values:
    for weight in weight_values:
        for p_value in p_values:

            knn_number += 1

            params = {
                "n_neighbors": neighbors,
                "weights": weight,
                "metric": "minkowski",
                "p": p_value,
            }

            model = create_knn(params)
            model.fit(X_train, y_train)

            metrics = validation_score(
                model, X_val, y_val
            )

            knn_candidates.append({
                "model": model,
                "params": params,
                **metrics,
            })

            print(
                f"KNN {knn_number}/{knn_count} | "
                f"Accuracy: {metrics['accuracy']:.4f} | "
                f"F1: {metrics['f1_score']:.4f}"
            )

best_knn_result = max(
    knn_candidates,
    key=lambda r: (
        r["accuracy"],
        r["f1_score"],
        r["roc_auc"],
    )
)

best_knn_params = best_knn_result["params"]

print("\nBest KNN parameters:")
print(best_knn_params)
print("Validation accuracy:", round(
    best_knn_result["accuracy"], 4
))

# --------------------------------------------------
# 9. HYBRID VOTING OPTIMIZATION
# --------------------------------------------------

print("\n" + "=" * 70)
print("OPTIMIZING HYBRID DT + KNN")
print("=" * 70)

# Refit the selected individual configurations on
# training data only for validation-based voting selection.
best_tree = create_tree(best_tree_params)
best_knn = create_knn(best_knn_params)

best_tree.fit(X_train, y_train)
best_knn.fit(X_train, y_train)

tree_val_prob = best_tree.predict_proba(X_val)[:, 1]
knn_val_prob = best_knn.predict_proba(X_val)[:, 1]

tree_val_pred = best_tree.predict(X_val)
knn_val_pred = best_knn.predict(X_val)

hybrid_candidates = []

# Test multiple soft-voting weights.
weight_combinations = [
    (1, 1),
    (2, 1),
    (3, 1),
    (4, 1),
    (1, 2),
    (1, 3),
]

for tree_weight, knn_weight in weight_combinations:

    combined_prob = (
        tree_weight * tree_val_prob
        + knn_weight * knn_val_prob
    ) / (tree_weight + knn_weight)

    combined_pred = (
        combined_prob >= 0.5
    ).astype(int)

    metrics = calculate_metrics(
        y_val,
        combined_pred,
        combined_prob,
    )

    hybrid_candidates.append({
        "voting": "soft",
        "tree_weight": tree_weight,
        "knn_weight": knn_weight,
        "predictions": combined_pred,
        "scores": combined_prob,
        **metrics,
    })

    print(
        f"Soft vote {tree_weight}:{knn_weight} | "
        f"Accuracy: {metrics['accuracy']:.4f} | "
        f"F1: {metrics['f1_score']:.4f}"
    )

# Test weighted hard voting.
for tree_weight, knn_weight in weight_combinations:

    weighted_votes = (
        tree_weight * tree_val_pred
        + knn_weight * knn_val_pred
    ) / (tree_weight + knn_weight)

    hard_predictions = (
        weighted_votes >= 0.5
    ).astype(int)

    metrics = calculate_metrics(
        y_val,
        hard_predictions,
        weighted_votes,
    )

    hybrid_candidates.append({
        "voting": "hard",
        "tree_weight": tree_weight,
        "knn_weight": knn_weight,
        "predictions": hard_predictions,
        "scores": weighted_votes,
        **metrics,
    })

    print(
        f"Hard vote {tree_weight}:{knn_weight} | "
        f"Accuracy: {metrics['accuracy']:.4f} | "
        f"F1: {metrics['f1_score']:.4f}"
    )

# Choose the best hybrid on validation data only.
best_hybrid = max(
    hybrid_candidates,
    key=lambda r: (
        r["accuracy"],
        r["f1_score"],
        r["roc_auc"],
    )
)

print("\nSELECTED HYBRID CONFIGURATION")
print("-" * 50)
print("Voting:", best_hybrid["voting"])
print(
    "Weights:",
    best_hybrid["tree_weight"],
    ":",
    best_hybrid["knn_weight"],
)
print("Validation accuracy:", round(
    best_hybrid["accuracy"], 4
))
print("Validation F1:", round(
    best_hybrid["f1_score"], 4
))

# --------------------------------------------------
# 10. REFIT SELECTED MODELS ON TRAIN + VALIDATION
# --------------------------------------------------

print("\nRefitting selected models on development data...")

X_development = development[feature_columns]
y_development = development[TARGET]

final_tree = create_tree(best_tree_params)
final_knn = create_knn(best_knn_params)

final_tree.fit(X_development, y_development)
final_knn.fit(X_development, y_development)

# --------------------------------------------------
# 11. FINAL TEST EVALUATION
# --------------------------------------------------

print("\n" + "=" * 70)
print("FINAL EVALUATION ON UNTOUCHED TEST DATA")
print("=" * 70)

tree_test_prob = final_tree.predict_proba(X_test)[:, 1]
knn_test_prob = final_knn.predict_proba(X_test)[:, 1]

tree_test_pred = final_tree.predict(X_test)
knn_test_pred = final_knn.predict(X_test)

final_results = []
final_predictions = {}

def record_result(name, predictions, scores):

    metrics = calculate_metrics(
        y_test, predictions, scores
    )

    final_results.append({
        "model": name,
        **metrics,
    })

    final_predictions[name] = predictions

    print(f"\n{name}")
    print("-" * 45)

    for metric, value in metrics.items():
        print(f"{metric:12}: {value:.4f}")

    return metrics


record_result(
    "Optimized Decision Tree",
    tree_test_pred,
    tree_test_prob,
)

record_result(
    "Optimized KNN",
    knn_test_pred,
    knn_test_prob,
)

# Final soft hybrid.
if best_hybrid["voting"] == "soft":

    final_hybrid_scores = (
        best_hybrid["tree_weight"] * tree_test_prob
        + best_hybrid["knn_weight"] * knn_test_prob
    ) / (
        best_hybrid["tree_weight"]
        + best_hybrid["knn_weight"]
    )

    final_hybrid_pred = (
        final_hybrid_scores >= 0.5
    ).astype(int)

else:

    final_weighted_votes = (
        best_hybrid["tree_weight"] * tree_test_pred
        + best_hybrid["knn_weight"] * knn_test_pred
    ) / (
        best_hybrid["tree_weight"]
        + best_hybrid["knn_weight"]
    )

    final_hybrid_scores = final_weighted_votes
    final_hybrid_pred = (
        final_weighted_votes >= 0.5
    ).astype(int)


record_result(
    "Optimized Hybrid DT + KNN",
    final_hybrid_pred,
    final_hybrid_scores,
)

# --------------------------------------------------
# 12. SAVE METRICS AND CONFUSION MATRICES
# --------------------------------------------------

results_df = pd.DataFrame(final_results)

results_df = results_df.sort_values(
    ["accuracy", "f1_score", "roc_auc"],
    ascending=False,
).reset_index(drop=True)

metrics_path = RESULTS_DIR / "hybrid_optimization_metrics.csv"
results_df.to_csv(metrics_path, index=False)

for name, predictions in final_predictions.items():

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Team 2 Won", "Team 1 Won"],
    )

    display.plot(values_format="d")

    safe_name = (
        name.lower()
        .replace(" ", "_")
        .replace("+", "plus")
    )

    plt.title(f"{name} - Final Test Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / f"{safe_name}_optimized_confusion.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

# --------------------------------------------------
# 13. SAVE OPTIMIZED MODELS
# --------------------------------------------------

joblib.dump(
    final_tree,
    MODEL_DIR / "optimized_decision_tree.joblib",
)

joblib.dump(
    final_knn,
    MODEL_DIR / "optimized_knn.joblib",
)

# Save both fitted components and selected voting setup.
optimized_hybrid = {
    "decision_tree": final_tree,
    "knn": final_knn,
    "voting": best_hybrid["voting"],
    "tree_weight": best_hybrid["tree_weight"],
    "knn_weight": best_hybrid["knn_weight"],
    "threshold": 0.5,
    "features": feature_columns,
}

joblib.dump(
    optimized_hybrid,
    MODEL_DIR / "optimized_hybrid_dt_knn.joblib",
)

# --------------------------------------------------
# 14. SAVE METADATA
# --------------------------------------------------

metadata = {
    "target": TARGET,
    "features": feature_columns,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "training_records": int(len(train)),
    "validation_records": int(len(validation)),
    "test_records": int(len(test)),
    "training_end_date": str(train["match_date"].max().date()),
    "validation_start_date": str(validation["match_date"].min().date()),
    "validation_end_date": str(validation["match_date"].max().date()),
    "test_start_date": str(test["match_date"].min().date()),
    "test_end_date": str(test["match_date"].max().date()),
    "best_tree_parameters": best_tree_params,
    "best_knn_parameters": best_knn_params,
    "hybrid_voting": best_hybrid["voting"],
    "hybrid_tree_weight": best_hybrid["tree_weight"],
    "hybrid_knn_weight": best_hybrid["knn_weight"],
    "validation_selection_metric": "accuracy",
    "final_test_used_for_tuning": False,
}

with open(
    MODEL_DIR / "hybrid_optimization_metadata.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(metadata, file, indent=4)

# --------------------------------------------------
# 15. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 70)
print("HYBRID OPTIMIZATION COMPLETED")
print("=" * 70)

print("\nFINAL TEST MODEL COMPARISON")
print(results_df.to_string(index=False))

best_individual_accuracy = max(
    results_df.loc[
        results_df["model"].isin([
            "Optimized Decision Tree",
            "Optimized KNN",
        ]),
        "accuracy",
    ]
)

hybrid_accuracy = results_df.loc[
    results_df["model"] == "Optimized Hybrid DT + KNN",
    "accuracy",
].iloc[0]

print("\nHYBRID PERFORMANCE CHECK")

if hybrid_accuracy > best_individual_accuracy:
    print("SUCCESS: Hybrid outperformed both individual models.")
elif hybrid_accuracy == best_individual_accuracy:
    print("Hybrid matched the best individual model.")
else:
    print("Hybrid has not yet outperformed the best individual model.")
    print("Do not force the result; further feature/model work is needed.")

print("\nSaved files:")
print("models/optimized_decision_tree.joblib")
print("models/optimized_knn.joblib")
print("models/optimized_hybrid_dt_knn.joblib")
print("models/hybrid_optimization_metadata.json")
print("results/hybrid_optimization_metrics.csv")
print("results/*_optimized_confusion.png")

print("\nPhase 6 completed.")
