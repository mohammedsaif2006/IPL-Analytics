
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "processed" / "match_features_engineered.csv"

CONFIG_PATH = (
    ROOT / "results" / "engineered_feature_experiment"
    / "selected_configurations.json"
)

OUTPUT_DIR = ROOT / "results" / "symmetric_model"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_END = pd.Timestamp("2019-04-19")
VALIDATION_END = pd.Timestamp("2022-04-08")

TARGET = "team1_won"
DATE_COL = "match_date"

CATEGORICAL_FEATURES = [
    "team1",
    "team2",
    "venue",
    "city",
    "season",
]

DIFFERENCE_FEATURES = [
    "elo_difference",
    "historical_win_rate_difference",
    "historical_wins_difference",
    "matches_played_difference",
    "recent_form_difference",
    "recent_wins_difference",
    "h2h_win_rate_difference",
    "h2h_wins_difference",
    "venue_win_rate_difference",
    "venue_experience_difference",
]


# ============================================================
# LOAD DATA AND SELECT CONFIGURATION
# ============================================================

print("=" * 70)
print("IPL SYMMETRY-AWARE DECISION TREE EXPERIMENT")
print("=" * 70)

df = pd.read_csv(DATA_PATH)
df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")

if df[DATE_COL].isna().any():
    raise ValueError("Some match dates could not be parsed.")

if df[TARGET].isna().any():
    raise ValueError("Target column contains missing values.")

df = df.sort_values([DATE_COL, "match_id"]).reset_index(drop=True)
with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    saved_config = json.load(file)

model_config = saved_config["all_features_decision_tree"]

parameters = model_config["parameters"]
saved_features = model_config["features"]

numeric_features = [
    col for col in saved_features
    if col in df.columns
    and col not in CATEGORICAL_FEATURES
    and pd.api.types.is_numeric_dtype(df[col])
]

categorical_features = [
    col for col in CATEGORICAL_FEATURES
    if col in df.columns
]

if not numeric_features:
    raise ValueError("No numeric features were loaded from the saved config.")

predictor_columns = numeric_features + categorical_features

required_columns = [
    TARGET, DATE_COL, "team1", "team2"
] + predictor_columns

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

print("\nDATASET:")
print(f"Total matches: {len(df)}")
print(f"Numeric features: {len(numeric_features)}")
print(f"Categorical features: {len(categorical_features)}")
print(f"Selected parameters: {parameters}")


# ============================================================
# CHRONOLOGICAL SPLIT
# ============================================================

train_df = df[df[DATE_COL] <= TRAIN_END].copy()

validation_df = df[
    (df[DATE_COL] > TRAIN_END)
    & (df[DATE_COL] <= VALIDATION_END)
].copy()

test_df = df[df[DATE_COL] > VALIDATION_END].copy()

print("\nDATA SPLIT:")
print(f"Training:   {len(train_df)}")
print(f"Validation: {len(validation_df)}")
print(f"Test:       {len(test_df)}")

if min(len(train_df), len(validation_df), len(test_df)) == 0:
    raise ValueError("One of the chronological data splits is empty.")

for name, part in [
    ("Training", train_df),
    ("Validation", validation_df),
    ("Test", test_df),
]:
    print(
        f"{name} dates: "
        f"{part[DATE_COL].min().date()} to "
        f"{part[DATE_COL].max().date()}"
    )

train_dates = set(train_df[DATE_COL].unique())
validation_dates = set(validation_df[DATE_COL].unique())
test_dates = set(test_df[DATE_COL].unique())

assert not train_dates.intersection(validation_dates)
assert not train_dates.intersection(test_dates)
assert not validation_dates.intersection(test_dates)

print("Date overlap checks: PASSED")


# ============================================================
# TEAM-ORDER REVERSAL
# ============================================================

def reverse_team_order(data):
    """
    Swap Team 1 and Team 2, reverse relative differences,
    and complement Team 1's Elo expected probability.
    """

    reversed_data = data.copy()

    # Swap matching team1_* and team2_* feature pairs.
    for col in predictor_columns:
        if not col.startswith("team1_"):
            continue

        other_col = "team2_" + col[len("team1_"):]

        if other_col in predictor_columns:
            original_team1 = data[col].copy()
            original_team2 = data[other_col].copy()

            reversed_data[col] = original_team2
            reversed_data[other_col] = original_team1

    # Swap categorical team names.
    if "team1" in reversed_data.columns and "team2" in reversed_data.columns:
        original_team1 = data["team1"].copy()
        original_team2 = data["team2"].copy()

        reversed_data["team1"] = original_team2
        reversed_data["team2"] = original_team1

    # Reverse relative difference features.
    for col in DIFFERENCE_FEATURES:
        if col in predictor_columns:
            reversed_data[col] = -data[col]

    # Reverse Team 1's expected Elo probability.
    probability_col = "team1_elo_expected_win_probability"

    if probability_col in predictor_columns:
        reversed_data[probability_col] = (
            1 - data[probability_col]
        )

    # The match winner is now expressed relative to the new Team 1.
    if TARGET in reversed_data.columns:
        reversed_data[TARGET] = 1 - data[TARGET]

    return reversed_data


# ============================================================
# MIRROR TRAINING DATA
# ============================================================

def augment_training_data(data):
    original = data.copy()
    mirrored = reverse_team_order(data)

    augmented = pd.concat(
        [original, mirrored],
        ignore_index=True
    )

    return augmented


# ============================================================
# BUILD MODEL
# ============================================================

def build_model():
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])

    tree_parameters = dict(parameters)

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", DecisionTreeClassifier(
            **tree_parameters,
            random_state=42
        )),
    ])

    return model


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(model, data, stage, dataset_name):
    X = data[predictor_columns]
    y = data[TARGET].astype(int)

    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).ravel()

    return {
        "dataset": dataset_name,
        "stage": stage,
        "matches": len(data),
        "accuracy": accuracy_score(y, predictions),
        "balanced_accuracy": balanced_accuracy_score(y, predictions),
        "precision": precision_score(
            y, predictions, zero_division=0
        ),
        "recall": recall_score(
            y, predictions, zero_division=0
        ),
        "f1": f1_score(
            y, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y, probabilities),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def robustness_metrics(model, data, dataset_name):
    original = data.copy()
    reversed_data = reverse_team_order(data)

    X_original = original[predictor_columns]
    X_reversed = reversed_data[predictor_columns]

    p_original = model.predict_proba(X_original)[:, 1]
    p_reversed = model.predict_proba(X_reversed)[:, 1]

    pred_original = (p_original >= 0.5).astype(int)
    pred_reversed = (p_reversed >= 0.5).astype(int)

    probability_error = np.abs(
        p_original + p_reversed - 1
    )

    consistency = np.mean(
        pred_reversed == (1 - pred_original)
    )

    return {
        "dataset": dataset_name,
        "prediction_consistency": consistency,
        "mean_probability_symmetry_error": np.mean(probability_error),
        "median_probability_symmetry_error": np.median(probability_error),
        "maximum_probability_symmetry_error": np.max(probability_error),
    }


# ============================================================
# EXPERIMENT 1: TRAIN ON ORIGINAL + MIRRORED TRAINING DATA
# ============================================================

print("\n" + "=" * 70)
print("EXPERIMENT 1: VALIDATION")
print("=" * 70)

augmented_train = augment_training_data(train_df)

print(f"Original training rows: {len(train_df)}")
print(f"Mirrored training rows: {len(train_df)}")
print(f"Total augmented rows:   {len(augmented_train)}")

model = build_model()

model.fit(
    augmented_train[predictor_columns],
    augmented_train[TARGET].astype(int)
)

validation_original_metrics = evaluate_model(
    model, validation_df, "symmetric", "validation_original"
)

validation_reversed = reverse_team_order(validation_df)

validation_reversed_metrics = evaluate_model(
    model, validation_reversed, "symmetric", "validation_reversed"
)

validation_robustness = robustness_metrics(
    model, validation_df, "validation"
)

validation_results = pd.DataFrame([
    validation_original_metrics,
    validation_reversed_metrics,
])

print("\nVALIDATION PERFORMANCE:")
print(validation_results.to_string(index=False))

print("\nVALIDATION ROBUSTNESS:")
for key, value in validation_robustness.items():
    print(f"{key}: {value}")


# ============================================================
# EXPERIMENT 2: FINAL TRAINING ON TRAIN + VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("EXPERIMENT 2: FINAL TEST")
print("=" * 70)

train_validation = pd.concat(
    [train_df, validation_df],
    ignore_index=True
)

augmented_train_validation = augment_training_data(
    train_validation
)

final_model = build_model()

final_model.fit(
    augmented_train_validation[predictor_columns],
    augmented_train_validation[TARGET].astype(int)
)

test_original_metrics = evaluate_model(
    final_model, test_df, "symmetric", "test_original"
)

test_reversed = reverse_team_order(test_df)

test_reversed_metrics = evaluate_model(
    final_model, test_reversed, "symmetric", "test_reversed"
)

test_robustness = robustness_metrics(
    final_model, test_df, "test"
)

test_results = pd.DataFrame([
    test_original_metrics,
    test_reversed_metrics,
])

print("\nTEST PERFORMANCE:")
print(test_results.to_string(index=False))

print("\nTEST ROBUSTNESS:")
for key, value in test_robustness.items():
    print(f"{key}: {value}")


# ============================================================
# SAVE RESULTS
# ============================================================

all_results = pd.concat(
    [validation_results, test_results],
    ignore_index=True
)

robustness_results = pd.DataFrame([
    {
        "dataset": "validation",
        **validation_robustness
    },
    {
        "dataset": "test",
        **test_robustness
    },
])

all_results.to_csv(
    OUTPUT_DIR / "symmetric_model_metrics.csv",
    index=False
)

robustness_results.to_csv(
    OUTPUT_DIR / "symmetric_robustness_metrics.csv",
    index=False
)

# Save match-level probabilities for final test inspection.
test_probabilities = final_model.predict_proba(
    test_df[predictor_columns]
)[:, 1]

reversed_test_probabilities = final_model.predict_proba(
    test_reversed[predictor_columns]
)[:, 1]

match_results = pd.DataFrame({
    "match_id": test_df["match_id"].values,
    "match_date": test_df[DATE_COL].values,
    "team1": test_df["team1"].values,
    "team2": test_df["team2"].values,
    "actual_team1_won": test_df[TARGET].values,
    "original_team1_win_probability": test_probabilities,
    "reversed_team1_win_probability": reversed_test_probabilities,
    "probability_symmetry_error": np.abs(
        test_probabilities + reversed_test_probabilities - 1
    ),
})

match_results.to_csv(
    OUTPUT_DIR / "test_match_probabilities.csv",
    index=False
)

# Save model and feature metadata.
import joblib

joblib.dump(
    final_model,
    OUTPUT_DIR / "symmetric_decision_tree.joblib"
)

metadata = {
    "model": "Symmetry-aware Decision Tree",
    "parameters": parameters,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "training_rows_before_augmentation": len(train_validation),
    "training_rows_after_augmentation": len(augmented_train_validation),
    "train_end": str(TRAIN_END.date()),
    "validation_end": str(VALIDATION_END.date()),
    "test_end": str(test_df[DATE_COL].max().date()),
}

with open(
    OUTPUT_DIR / "model_metadata.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metadata, file, indent=4)

print("\n" + "=" * 70)
print("OUTPUT FILES")
print("=" * 70)

for path in sorted(OUTPUT_DIR.iterdir()):
    print(path)

print("\nSYMMETRY-AWARE MODEL EXPERIMENT COMPLETED.")
