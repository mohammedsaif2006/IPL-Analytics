
"""
IPL Match Win Probability Prediction
Phase 13: Decision Tree + KNN Hybrid Voting Comparison

Dataset: match_features_engineered.csv
Split: Chronological, date-grouped 728 / 160 / 202
Selection: Validation balanced accuracy
Evaluation: Retrospective test comparison

This is a separate experiment. It does not overwrite previous models.
"""

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    ROOT / "data" / "processed"
    / "match_features_engineered.csv"
)

MODEL_DIR = ROOT / "models" / "hybrid_voting"
RESULTS_DIR = ROOT / "results" / "hybrid_voting"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TARGET = "team1_won"

print("\n" + "=" * 75)
print("IPL DECISION TREE + KNN HYBRID VOTING EXPERIMENT")
print("=" * 75)

if not DATA_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_FILE}"
    )

# --------------------------------------------------
# 2. LOAD AND VALIDATE DATA
# --------------------------------------------------

df = pd.read_csv(DATA_FILE)

required_columns = [
    "match_id",
    "match_date",
    TARGET
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(
            f"Required column missing: {column}"
        )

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

if not set(df[TARGET].unique()).issubset({0, 1}):
    raise ValueError("Target must contain only 0 and 1.")

print("\nDataset shape:", df.shape)

# --------------------------------------------------
# 3. SELECT THE SAME FEATURES AS THE RECENT
#    ENGINEERED-FEATURE EXPERIMENT
# --------------------------------------------------

excluded_columns = {
    "match_id",
    "match_date",
    TARGET,
    "winner",
    "result",
    "result_margin",
    "method",
    "player_of_match",
    "umpire1",
    "umpire2",
    "umpire3"
}

numeric_features = [
    column
    for column in df.select_dtypes(
        include=[np.number]
    ).columns
    if column not in excluded_columns
]

# Keep only features that have at least one usable value.
numeric_features = [
    column
    for column in numeric_features
    if df[column].notna().any()
]

if not numeric_features:
    raise ValueError("No numeric model features found.")

X = df[numeric_features].copy()
y = df[TARGET].copy()

print("Numeric features:", len(numeric_features))
print("Feature names:")
print(numeric_features)

# --------------------------------------------------
# 4. CHRONOLOGICAL, DATE-GROUPED SPLIT
# --------------------------------------------------

# Use the same date-grouped 80/20/20 structure
# as the recent advanced-model experiment.

test_index = int(len(df) * 0.80)
test_start_date = df.loc[
    test_index, "match_date"
]

development = df[
    df["match_date"] < test_start_date
].copy()

test = df[
    df["match_date"] >= test_start_date
].copy()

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
    raise ValueError("A chronological split is empty.")

for name, part in [
    ("Training", train),
    ("Validation", validation),
    ("Testing", test)
]:
    if part[TARGET].nunique() != 2:
        raise ValueError(
            f"{name} split must contain both target classes."
        )

assert (
    train["match_date"].max()
    < validation["match_date"].min()
)

assert (
    validation["match_date"].max()
    < test["match_date"].min()
)

X_train = train[numeric_features]
y_train = train[TARGET]

X_val = validation[numeric_features]
y_val = validation[TARGET]

X_test = test[numeric_features]
y_test = test[TARGET]

print("\nCHRONOLOGICAL SPLIT")
print("-" * 60)

for name, part in [
    ("Training", train),
    ("Validation", validation),
    ("Testing", test)
]:
    print(
        f"{name:12} | {len(part):4} matches | "
        f"{part['match_date'].min().date()} to "
        f"{part['match_date'].max().date()}"
    )

# --------------------------------------------------
# 5. PREPROCESSING
# --------------------------------------------------

def create_preprocessor():

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])


def create_tree(params):

    return Pipeline([
        ("preprocessing", create_preprocessor()),
        (
            "classifier",
            DecisionTreeClassifier(
                **params,
                random_state=RANDOM_STATE
            )
        )
    ])


def create_knn(params):

    return Pipeline([
        ("preprocessing", create_preprocessor()),
        (
            "classifier",
            KNeighborsClassifier(**params)
        )
    ])


# --------------------------------------------------
# 6. METRIC CALCULATION
# --------------------------------------------------

def calculate_metrics(actual, predictions, scores):

    return {
        "accuracy": accuracy_score(
            actual, predictions
        ),
        "balanced_accuracy": balanced_accuracy_score(
            actual, predictions
        ),
        "precision": precision_score(
            actual, predictions, zero_division=0
        ),
        "recall": recall_score(
            actual, predictions, zero_division=0
        ),
        "f1_score": f1_score(
            actual, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(
            actual, scores
        )
    }


def get_probabilities(model, features):

    return model.predict_proba(features)[:, 1]


# --------------------------------------------------
# 7. DECISION TREE TUNING
# --------------------------------------------------

print("\n" + "=" * 75)
print("DECISION TREE VALIDATION SEARCH")
print("=" * 75)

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

counter = 0

for depth in tree_depths:
    for leaf in leaf_values:
        for split in split_values:
            for class_weight in class_weights:

                counter += 1

                params = {
                    "max_depth": depth,
                    "min_samples_leaf": leaf,
                    "min_samples_split": split,
                    "class_weight": class_weight
                }

                model = create_tree(params)
                model.fit(X_train, y_train)

                probabilities = get_probabilities(
                    model, X_val
                )

                predictions = (
                    probabilities >= 0.5
                ).astype(int)

                metrics = calculate_metrics(
                    y_val, predictions, probabilities
                )

                tree_candidates.append({
                    "model": model,
                    "params": params,
                    **metrics
                })

                print(
                    f"Tree {counter}/{tree_count} | "
                    f"Balanced Accuracy: "
                    f"{metrics['balanced_accuracy']:.4f}"
                )

best_tree_result = max(
    tree_candidates,
    key=lambda result: (
        result["balanced_accuracy"],
        result["f1_score"],
        result["roc_auc"]
    )
)

best_tree_params = best_tree_result["params"]

print("\nBest Decision Tree parameters:")
print(best_tree_params)
print(
    "Validation balanced accuracy:",
    round(best_tree_result["balanced_accuracy"], 4)
)

# --------------------------------------------------
# 8. KNN TUNING
# --------------------------------------------------

print("\n" + "=" * 75)
print("KNN VALIDATION SEARCH")
print("=" * 75)

knn_candidates = []

neighbor_values = [5, 9, 15, 21, 31]
weight_values = ["uniform", "distance"]
p_values = [1, 2]

knn_count = (
    len(neighbor_values)
    * len(weight_values)
    * len(p_values)
)

counter = 0

for neighbors in neighbor_values:
    for weight in weight_values:
        for p_value in p_values:

            counter += 1

            params = {
                "n_neighbors": neighbors,
                "weights": weight,
                "metric": "minkowski",
                "p": p_value
            }

            model = create_knn(params)
            model.fit(X_train, y_train)

            probabilities = get_probabilities(
                model, X_val
            )

            predictions = (
                probabilities >= 0.5
            ).astype(int)

            metrics = calculate_metrics(
                y_val, predictions, probabilities
            )

            knn_candidates.append({
                "model": model,
                "params": params,
                **metrics
            })

            print(
                f"KNN {counter}/{knn_count} | "
                f"Balanced Accuracy: "
                f"{metrics['balanced_accuracy']:.4f}"
            )

best_knn_result = max(
    knn_candidates,
    key=lambda result: (
        result["balanced_accuracy"],
        result["f1_score"],
        result["roc_auc"]
    )
)

best_knn_params = best_knn_result["params"]

print("\nBest KNN parameters:")
print(best_knn_params)
print(
    "Validation balanced accuracy:",
    round(best_knn_result["balanced_accuracy"], 4)
)

# --------------------------------------------------
# 9. TRAIN SELECTED INDIVIDUAL MODELS
# --------------------------------------------------

best_tree = create_tree(best_tree_params)
best_knn = create_knn(best_knn_params)

best_tree.fit(X_train, y_train)
best_knn.fit(X_train, y_train)

tree_val_prob = get_probabilities(best_tree, X_val)
knn_val_prob = get_probabilities(best_knn, X_val)

tree_val_pred = (
    tree_val_prob >= 0.5
).astype(int)

knn_val_pred = (
    knn_val_prob >= 0.5
).astype(int)

# --------------------------------------------------
# 10. HYBRID VOTING SEARCH
# --------------------------------------------------

print("\n" + "=" * 75)
print("HYBRID DT + KNN VOTING SEARCH")
print("=" * 75)

hybrid_candidates = []

weight_combinations = [
    (1, 1),
    (2, 1),
    (3, 1),
    (1, 2),
    (1, 3)
]

# Soft voting: combine predicted probabilities.
for tree_weight, knn_weight in weight_combinations:

    combined_prob = (
        tree_weight * tree_val_prob
        + knn_weight * knn_val_prob
    ) / (tree_weight + knn_weight)

    predictions = (
        combined_prob >= 0.5
    ).astype(int)

    metrics = calculate_metrics(
        y_val, predictions, combined_prob
    )

    hybrid_candidates.append({
        "voting": "soft",
        "tree_weight": tree_weight,
        "knn_weight": knn_weight,
        **metrics
    })

    print(
        f"Soft {tree_weight}:{knn_weight} | "
        f"Balanced Accuracy: "
        f"{metrics['balanced_accuracy']:.4f} | "
        f"F1: {metrics['f1_score']:.4f}"
    )

# Weighted hard voting: combine binary predictions.
for tree_weight, knn_weight in weight_combinations:

    combined_score = (
        tree_weight * tree_val_pred
        + knn_weight * knn_val_pred
    ) / (tree_weight + knn_weight)

    predictions = (
        combined_score >= 0.5
    ).astype(int)

    metrics = calculate_metrics(
        y_val, predictions, combined_score
    )

    hybrid_candidates.append({
        "voting": "hard",
        "tree_weight": tree_weight,
        "knn_weight": knn_weight,
        **metrics
    })

    print(
        f"Hard {tree_weight}:{knn_weight} | "
        f"Balanced Accuracy: "
        f"{metrics['balanced_accuracy']:.4f} | "
        f"F1: {metrics['f1_score']:.4f}"
    )

best_hybrid = max(
    hybrid_candidates,
    key=lambda result: (
        result["balanced_accuracy"],
        result["f1_score"],
        result["roc_auc"]
    )
)

print("\nSELECTED HYBRID")
print("-" * 60)
print("Voting:", best_hybrid["voting"])
print(
    "Weights:",
    f"{best_hybrid['tree_weight']}:"
    f"{best_hybrid['knn_weight']}"
)
print(
    "Validation balanced accuracy:",
    round(best_hybrid["balanced_accuracy"], 4)
)
print(
    "Validation F1:",
    round(best_hybrid["f1_score"], 4)
)

# --------------------------------------------------
# 11. REFIT ON DEVELOPMENT DATA
# --------------------------------------------------

print("\nRefitting selected models on development data...")

X_development = development[numeric_features]
y_development = development[TARGET]

final_tree = create_tree(best_tree_params)
final_knn = create_knn(best_knn_params)

final_tree.fit(X_development, y_development)
final_knn.fit(X_development, y_development)

# --------------------------------------------------
# 12. RETROSPECTIVE TEST EVALUATION
# --------------------------------------------------

print("\n" + "=" * 75)
print("RETROSPECTIVE TEST COMPARISON")
print("=" * 75)

tree_test_prob = get_probabilities(final_tree, X_test)
knn_test_prob = get_probabilities(final_knn, X_test)

tree_test_pred = (
    tree_test_prob >= 0.5
).astype(int)

knn_test_pred = (
    knn_test_prob >= 0.5
).astype(int)

if best_hybrid["voting"] == "soft":

    hybrid_test_scores = (
        best_hybrid["tree_weight"] * tree_test_prob
        + best_hybrid["knn_weight"] * knn_test_prob
    ) / (
        best_hybrid["tree_weight"]
        + best_hybrid["knn_weight"]
    )

else:

    hybrid_test_scores = (
        best_hybrid["tree_weight"] * tree_test_pred
        + best_hybrid["knn_weight"] * knn_test_pred
    ) / (
        best_hybrid["tree_weight"]
        + best_hybrid["knn_weight"]
    )

hybrid_test_pred = (
    hybrid_test_scores >= 0.5
).astype(int)

model_predictions = {
    "Decision Tree": (
        tree_test_pred, tree_test_prob
    ),
    "KNN": (
        knn_test_pred, knn_test_prob
    ),
    "Hybrid DT + KNN": (
        hybrid_test_pred, hybrid_test_scores
    )
}

test_results = []

for name, (predictions, scores) in model_predictions.items():

    metrics = calculate_metrics(
        y_test, predictions, scores
    )

    test_results.append({
        "model": name,
        **metrics
    })

    print(f"\n{name}")
    print("-" * 45)

    for metric, value in metrics.items():
        print(f"{metric:22}: {value:.4f}")

results_df = pd.DataFrame(test_results)

# --------------------------------------------------
# 13. SAVE RESULTS AND CONFUSION MATRICES
# --------------------------------------------------

results_path = (
    RESULTS_DIR / "hybrid_voting_test_metrics.csv"
)

results_df.to_csv(results_path, index=False)

for name, (predictions, scores) in model_predictions.items():

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Team 2 Won", "Team 1 Won"]
    )

    display.plot(values_format="d")

    plt.title(f"{name} - Retrospective Test")
    plt.tight_layout()

    safe_name = (
        name.lower()
        .replace(" ", "_")
        .replace("+", "plus")
    )

    plt.savefig(
        RESULTS_DIR / f"{safe_name}_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

# --------------------------------------------------
# 14. SAVE MODEL ARTIFACTS
# --------------------------------------------------

joblib.dump(
    final_tree,
    MODEL_DIR / "decision_tree.joblib"
)

joblib.dump(
    final_knn,
    MODEL_DIR / "knn.joblib"
)

hybrid_model = {
    "decision_tree": final_tree,
    "knn": final_knn,
    "voting": best_hybrid["voting"],
    "tree_weight": best_hybrid["tree_weight"],
    "knn_weight": best_hybrid["knn_weight"],
    "threshold": 0.5,
    "features": numeric_features
}

joblib.dump(
    hybrid_model,
    MODEL_DIR / "hybrid_dt_knn.joblib"
)

# --------------------------------------------------
# 15. SAVE METADATA
# --------------------------------------------------

metadata = {
    "experiment": "Decision Tree + KNN Hybrid Voting",
    "dataset": str(DATA_FILE.relative_to(ROOT)),
    "target": TARGET,
    "features": numeric_features,
    "feature_count": len(numeric_features),
    "training_records": int(len(train)),
    "validation_records": int(len(validation)),
    "test_records": int(len(test)),
    "training_end_date": str(
        train["match_date"].max().date()
    ),
    "validation_start_date": str(
        validation["match_date"].min().date()
    ),
    "validation_end_date": str(
        validation["match_date"].max().date()
    ),
    "test_start_date": str(
        test["match_date"].min().date()
    ),
    "test_end_date": str(
        test["match_date"].max().date()
    ),
    "decision_tree_parameters": best_tree_params,
    "knn_parameters": best_knn_params,
    "hybrid_voting": best_hybrid["voting"],
    "tree_weight": best_hybrid["tree_weight"],
    "knn_weight": best_hybrid["knn_weight"],
    "selection_metric": "validation_balanced_accuracy",
    "test_evaluation": "retrospective",
    "test_used_for_tuning": False
}

with open(
    MODEL_DIR / "hybrid_voting_metadata.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metadata, file, indent=4)

# --------------------------------------------------
# 16. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 75)
print("HYBRID VOTING EXPERIMENT COMPLETED")
print("=" * 75)

print("\nTEST METRIC COMPARISON")
print(results_df.to_string(index=False))

best_individual = max(
    results_df[
        results_df["model"].isin(
            ["Decision Tree", "KNN"]
        )
    ]["balanced_accuracy"]
)

hybrid_balanced = results_df.loc[
    results_df["model"] == "Hybrid DT + KNN",
    "balanced_accuracy"
].iloc[0]

print("\nHYBRID PERFORMANCE CHECK")

if hybrid_balanced > best_individual:
    print(
        "Hybrid outperformed both individual models "
        "on retrospective balanced accuracy."
    )
elif hybrid_balanced == best_individual:
    print(
        "Hybrid matched the best individual model "
        "on retrospective balanced accuracy."
    )
else:
    print(
        "Hybrid did not outperform the best individual "
        "model on retrospective balanced accuracy."
    )

print("\nSaved files:")
print("models/hybrid_voting/decision_tree.joblib")
print("models/hybrid_voting/knn.joblib")
print("models/hybrid_voting/hybrid_dt_knn.joblib")
print("models/hybrid_voting/hybrid_voting_metadata.json")
print("results/hybrid_voting/hybrid_voting_test_metrics.csv")
print("results/hybrid_voting/*_confusion_matrix.png")

print("\nExperiment completed successfully.")
