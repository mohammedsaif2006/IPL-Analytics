
from pathlib import Path
import json

import joblib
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
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "processed" / "match_features_engineered.csv"

CONFIG_PATH = (
    ROOT / "results" / "engineered_feature_experiment"
    / "selected_configurations.json"
)

OUTPUT_DIR = ROOT / "results" / "symmetry_ensemble"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATE_COL = "match_date"
TARGET = "team1_won"
MATCH_ID = "match_id"

TRAIN_END = pd.Timestamp("2019-04-19")
VALIDATION_END = pd.Timestamp("2022-04-08")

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
# LOAD DATA
# ============================================================

print("=" * 72)
print("IPL SYMMETRY-ENFORCED PREDICTION EXPERIMENT")
print("=" * 72)

df = pd.read_csv(DATA_PATH)
df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")

if df[DATE_COL].isna().any():
    raise ValueError("Invalid or missing match dates found.")

if df[TARGET].isna().any():
    raise ValueError("Missing target values found.")

df = df.sort_values([DATE_COL, MATCH_ID]).reset_index(drop=True)

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    saved_config = json.load(f)

model_config = saved_config["all_features_decision_tree"]

parameters = model_config["parameters"]
numeric_features = [
    col for col in model_config["features"]
    if col in df.columns
    and col not in CATEGORICAL_FEATURES
    and pd.api.types.is_numeric_dtype(df[col])
]

categorical_features = [
    col for col in CATEGORICAL_FEATURES if col in df.columns
]

predictor_columns = numeric_features + categorical_features

required = [
    MATCH_ID, DATE_COL, TARGET, "team1", "team2"
] + predictor_columns

missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

print("\nDATASET")
print(f"Matches: {len(df)}")
print(f"Numeric features: {len(numeric_features)}")
print(f"Categorical features: {len(categorical_features)}")
print(f"Decision Tree parameters: {parameters}")


# ============================================================
# CHRONOLOGICAL SPLIT
# ============================================================

train_df = df[df[DATE_COL] <= TRAIN_END].copy()

validation_df = df[
    (df[DATE_COL] > TRAIN_END)
    & (df[DATE_COL] <= VALIDATION_END)
].copy()

test_df = df[df[DATE_COL] > VALIDATION_END].copy()

print("\nDATA SPLIT")
print(f"Training: {len(train_df)}")
print(f"Validation: {len(validation_df)}")
print(f"Test: {len(test_df)}")

for name, part in [
    ("Training", train_df),
    ("Validation", validation_df),
    ("Test", test_df),
]:
    print(
        f"{name} dates: {part[DATE_COL].min().date()} "
        f"to {part[DATE_COL].max().date()}"
    )

assert set(train_df[DATE_COL]).isdisjoint(set(validation_df[DATE_COL]))
assert set(train_df[DATE_COL]).isdisjoint(set(test_df[DATE_COL]))
assert set(validation_df[DATE_COL]).isdisjoint(set(test_df[DATE_COL]))

print("Date overlap checks: PASSED")


# ============================================================
# REVERSE TEAM ORDER
# ============================================================

def reverse_team_order(data):
    reversed_data = data.copy()

    # Swap all matching team1_* and team2_* predictor pairs.
    for col in predictor_columns:
        if not col.startswith("team1_"):
            continue

        other_col = "team2_" + col[len("team1_"):]

        if other_col in predictor_columns:
            reversed_data[col] = data[other_col].to_numpy()
            reversed_data[other_col] = data[col].to_numpy()

    # Swap team names.
    reversed_data["team1"] = data["team2"].to_numpy()
    reversed_data["team2"] = data["team1"].to_numpy()

    # Reverse relative differences.
    for col in DIFFERENCE_FEATURES:
        if col in predictor_columns:
            reversed_data[col] = -data[col]

    # Complement expected Elo probability.
    elo_probability = "team1_elo_expected_win_probability"

    if elo_probability in predictor_columns:
        reversed_data[elo_probability] = 1 - data[elo_probability]

    # Reverse target when present.
    if TARGET in data.columns:
        reversed_data[TARGET] = 1 - data[TARGET]

    return reversed_data


# ============================================================
# MIRROR TRAINING DATA
# ============================================================

def augment_training_data(data):
    original = data.copy()
    mirrored = reverse_team_order(data)

    return pd.concat(
        [original, mirrored],
        ignore_index=True
    )


# ============================================================
# MODEL PIPELINE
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

    return Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", DecisionTreeClassifier(
            **parameters,
            random_state=42
        )),
    ])


def fit_original_model(data):
    model = build_model()
    model.fit(
        data[predictor_columns],
        data[TARGET].astype(int)
    )
    return model


def fit_symmetric_model(data):
    augmented = augment_training_data(data)
    model = build_model()

    model.fit(
        augmented[predictor_columns],
        augmented[TARGET].astype(int)
    )

    return model


# ============================================================
# PROBABILITY METHODS
# ============================================================

def get_raw_probability(model, data):
    return model.predict_proba(
        data[predictor_columns]
    )[:, 1]


def get_symmetry_enforced_probability(model, data):
    """
    P_final(A,B) = [P(A,B) + 1 - P(B,A)] / 2
    """

    reversed_data = reverse_team_order(data)

    p_original = get_raw_probability(model, data)
    p_reversed = get_raw_probability(model, reversed_data)

    p_final = (p_original + (1 - p_reversed)) / 2

    return p_final, p_original, p_reversed


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(data, probabilities, method, split_name):
    y_true = data[TARGET].astype(int).to_numpy()
    predictions = (probabilities >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "split": split_name,
        "method": method,
        "matches": len(data),
        "accuracy": accuracy_score(y_true, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, predictions
        ),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def calculate_symmetry_error(model, data):
    p_original = get_raw_probability(model, data)
    p_reversed = get_raw_probability(
        model, reverse_team_order(data)
    )

    errors = np.abs(p_original + p_reversed - 1)

    return {
        "mean_symmetry_error": float(np.mean(errors)),
        "median_symmetry_error": float(np.median(errors)),
        "maximum_symmetry_error": float(np.max(errors)),
    }


# ============================================================
# EXPERIMENT 1: VALIDATION
# ============================================================

print("\n" + "=" * 72)
print("VALIDATION EXPERIMENT")
print("=" * 72)

original_validation_model = fit_original_model(train_df)
symmetric_validation_model = fit_symmetric_model(train_df)

validation_original_raw = get_raw_probability(
    original_validation_model, validation_df
)

validation_symmetric_raw = get_raw_probability(
    symmetric_validation_model, validation_df
)

validation_original_enforced, _, _ = (
    get_symmetry_enforced_probability(
        original_validation_model, validation_df
    )
)

validation_symmetric_enforced, _, _ = (
    get_symmetry_enforced_probability(
        symmetric_validation_model, validation_df
    )
)

validation_rows = [
    calculate_metrics(
        validation_df,
        validation_original_raw,
        "original_DT_raw",
        "validation"
    ),
    calculate_metrics(
        validation_df,
        validation_symmetric_raw,
        "symmetric_DT_raw",
        "validation"
    ),
    calculate_metrics(
        validation_df,
        validation_original_enforced,
        "original_DT_symmetry_enforced",
        "validation"
    ),
    calculate_metrics(
        validation_df,
        validation_symmetric_enforced,
        "symmetric_DT_symmetry_enforced",
        "validation"
    ),
]

validation_results = pd.DataFrame(validation_rows)

print("\nVALIDATION METRICS")
print(validation_results.to_string(index=False))

print("\nVALIDATION RAW MODEL SYMMETRY ERRORS")
print(
    "Original DT:",
    calculate_symmetry_error(
        original_validation_model, validation_df
    )
)
print(
    "Symmetric DT:",
    calculate_symmetry_error(
        symmetric_validation_model, validation_df
    )
)


# ============================================================
# FINAL MODELS: TRAIN + VALIDATION
# ============================================================

print("\n" + "=" * 72)
print("FINAL TRAINING AND TEST EVALUATION")
print("=" * 72)

train_validation = pd.concat(
    [train_df, validation_df],
    ignore_index=True
)

final_original_model = fit_original_model(train_validation)
final_symmetric_model = fit_symmetric_model(train_validation)


# ============================================================
# TEST PREDICTIONS
# ============================================================

test_original_raw = get_raw_probability(
    final_original_model, test_df
)

test_symmetric_raw = get_raw_probability(
    final_symmetric_model, test_df
)

test_original_enforced, original_p, original_reverse_p = (
    get_symmetry_enforced_probability(
        final_original_model, test_df
    )
)

test_symmetric_enforced, symmetric_p, symmetric_reverse_p = (
    get_symmetry_enforced_probability(
        final_symmetric_model, test_df
    )
)

test_rows = [
    calculate_metrics(
        test_df,
        test_original_raw,
        "original_DT_raw",
        "test"
    ),
    calculate_metrics(
        test_df,
        test_symmetric_raw,
        "symmetric_DT_raw",
        "test"
    ),
    calculate_metrics(
        test_df,
        test_original_enforced,
        "original_DT_symmetry_enforced",
        "test"
    ),
    calculate_metrics(
        test_df,
        test_symmetric_enforced,
        "symmetric_DT_symmetry_enforced",
        "test"
    ),
]

test_results = pd.DataFrame(test_rows)

print("\nFINAL TEST METRICS")
print(test_results.to_string(index=False))


# ============================================================
# TEST ROBUSTNESS
# ============================================================

print("\nTEST RAW MODEL SYMMETRY ERRORS")

original_error = calculate_symmetry_error(
    final_original_model, test_df
)

symmetric_error = calculate_symmetry_error(
    final_symmetric_model, test_df
)

print("Original DT:", original_error)
print("Symmetric DT:", symmetric_error)

# The enforced probability must be complementary by construction.
enforced_original_reverse = (
    (original_p + (1 - original_reverse_p)) / 2
)

enforced_reverse_original = (
    (original_reverse_p + (1 - original_p)) / 2
)

enforced_symmetry_error = np.abs(
    enforced_original_reverse
    + enforced_reverse_original - 1
)

print(
    "\nOriginal DT enforced mean symmetry error:",
    float(np.mean(enforced_symmetry_error))
)


# ============================================================
# SAVE MATCH-LEVEL RESULTS
# ============================================================

match_results = pd.DataFrame({
    "match_id": test_df[MATCH_ID].to_numpy(),
    "match_date": test_df[DATE_COL].to_numpy(),
    "team1": test_df["team1"].to_numpy(),
    "team2": test_df["team2"].to_numpy(),
    "actual_team1_won": test_df[TARGET].to_numpy(),

    "original_DT_raw_probability": test_original_raw,
    "symmetric_DT_raw_probability": test_symmetric_raw,

    "original_DT_reversed_probability": original_reverse_p,
    "symmetric_DT_reversed_probability": symmetric_reverse_p,

    "original_DT_enforced_probability": test_original_enforced,
    "symmetric_DT_enforced_probability": test_symmetric_enforced,
})

match_results.to_csv(
    OUTPUT_DIR / "test_match_probabilities.csv",
    index=False
)

# Save model comparison.
all_metrics = pd.concat(
    [validation_results, test_results],
    ignore_index=True
)

all_metrics.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False
)

# Save models.
joblib.dump(
    final_original_model,
    OUTPUT_DIR / "original_decision_tree.joblib"
)

joblib.dump(
    final_symmetric_model,
    OUTPUT_DIR / "symmetric_decision_tree.joblib"
)

# Save metadata.
metadata = {
    "experiment": "Symmetry-enforced prediction",
    "parameters": parameters,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "train_matches": len(train_df),
    "validation_matches": len(validation_df),
    "test_matches": len(test_df),
    "final_training_matches_before_augmentation": len(train_validation),
    "final_training_matches_after_augmentation": (
        len(train_validation) * 2
    ),
    "train_end": str(TRAIN_END.date()),
    "validation_end": str(VALIDATION_END.date()),
    "test_end": str(test_df[DATE_COL].max().date()),
    "symmetry_formula": (
        "(P(original_order) + 1 - P(reversed_order)) / 2"
    ),
}

with open(
    OUTPUT_DIR / "experiment_metadata.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metadata, f, indent=4)

print("\n" + "=" * 72)
print("SAVED OUTPUT FILES")
print("=" * 72)

for path in sorted(OUTPUT_DIR.iterdir()):
    print(path)

print("\nSYMMETRY-ENFORCED EXPERIMENT COMPLETED SUCCESSFULLY.")
