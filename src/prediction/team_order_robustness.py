
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
)


# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    ROOT / "data" / "processed"
    / "match_features_engineered.csv"
)

CONFIG_FILE = (
    ROOT / "results" / "engineered_feature_experiment"
    / "selected_configurations.json"
)

OUTPUT_DIR = (
    ROOT / "results" / "team_order_robustness"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# CHRONOLOGICAL SPLIT
# ---------------------------------------------------------

TRAIN_END = pd.Timestamp("2019-04-19")
VALIDATION_END = pd.Timestamp("2022-04-08")

TARGET = "team1_won"

CATEGORICAL_FEATURES = [
    "team1",
    "team2",
    "venue",
    "city",
    "season",
]

EXCLUDED_NUMERIC = {
    "match_id",
    "team1_won",
    "toss_winner_is_team1",
}


# ---------------------------------------------------------
# BUILD MODEL
# ---------------------------------------------------------

def build_model(parameters, numeric_features):

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

    classifier = DecisionTreeClassifier(
        **parameters,
        random_state=42,
    )

    return Pipeline([
        ("preprocessing", preprocessing),
        ("model", classifier),
    ])


# ---------------------------------------------------------
# SWAP TEAM ORDER
# ---------------------------------------------------------

def reverse_team_order(data, predictor_columns):

    swapped = data.copy()

    # Swap all matching team1_* and team2_* columns.
    for col in predictor_columns:

        if not col.startswith("team1_"):
            continue

        counterpart = "team2_" + col[len("team1_"):]

        if counterpart in predictor_columns:

            original_team1 = data[col].copy()
            original_team2 = data[counterpart].copy()

            swapped[col] = original_team2
            swapped[counterpart] = original_team1

    # Swap categorical team names.
    original_team1 = data["team1"].copy()
    original_team2 = data["team2"].copy()

    swapped["team1"] = original_team2
    swapped["team2"] = original_team1

    # Reverse all team1-minus-team2 difference features.
    difference_features = [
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

    for col in difference_features:

        if col in predictor_columns:
            swapped[col] = -data[col]

    # Expected probability that Team 1 wins becomes
    # the probability that the original Team 2 wins.
    probability_col = "team1_elo_expected_win_probability"

    if probability_col in predictor_columns:
        swapped[probability_col] = (
            1 - data[probability_col]
        )

    # Average team Elo does not change.
    return swapped


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    print("=" * 70)
    print("IPL TEAM-ORDER ROBUSTNESS TEST")
    print("=" * 70)

    df = pd.read_csv(DATA_FILE)

    df["match_date"] = pd.to_datetime(df["match_date"])

    df = df.sort_values(
        ["match_date", "match_id"]
    ).reset_index(drop=True)

    # -----------------------------------------------------
    # CHRONOLOGICAL SPLIT
    # -----------------------------------------------------

    train = df[df["match_date"] <= TRAIN_END].copy()

    validation = df[
        (df["match_date"] > TRAIN_END)
        & (df["match_date"] <= VALIDATION_END)
    ].copy()

    test = df[df["match_date"] > VALIDATION_END].copy()

    if (len(train), len(validation), len(test)) != (728, 160, 202):
        raise ValueError("Unexpected chronological split sizes.")

    print("\nDATA SPLIT:")
    print("Training:", len(train))
    print("Validation:", len(validation))
    print("Test:", len(test))

    # -----------------------------------------------------
    # LOAD EXISTING SELECTED PARAMETERS
    # -----------------------------------------------------

    with open(CONFIG_FILE, "r", encoding="utf-8") as file:
        configurations = json.load(file)

    config_key = "all_features_decision_tree"

    if config_key not in configurations:
        raise ValueError(
            f"Configuration not found: {config_key}"
        )

    selected_config = configurations[config_key]

    numeric_features = selected_config["features"]
    parameters = selected_config["parameters"]

    predictor_columns = (
        numeric_features + CATEGORICAL_FEATURES
    )

    print("\nMODEL: Full-feature Decision Tree")
    print("Selected parameters:", parameters)
    print("Numeric features:", len(numeric_features))
    print("Categorical features:", len(CATEGORICAL_FEATURES))

    # -----------------------------------------------------
    # TRAIN FINAL MODEL ON TRAIN + VALIDATION
    # -----------------------------------------------------

    train_validation = pd.concat(
        [train, validation],
        ignore_index=True,
    )

    X_train = train_validation[predictor_columns].copy()
    y_train = train_validation[TARGET].astype(int)

    X_test = test[predictor_columns].copy()
    y_test = test[TARGET].astype(int)

    model = build_model(
        parameters,
        numeric_features,
    )

    model.fit(X_train, y_train)

    # -----------------------------------------------------
    # ORIGINAL TEST PREDICTIONS
    # -----------------------------------------------------

    original_probabilities = model.predict_proba(
        X_test
    )[:, 1]

    original_predictions = (
        original_probabilities >= 0.5
    ).astype(int)

    # -----------------------------------------------------
    # REVERSED TEST PREDICTIONS
    # -----------------------------------------------------

    X_test_swapped = reverse_team_order(
        X_test,
        predictor_columns,
    )

    swapped_probabilities = model.predict_proba(
        X_test_swapped
    )[:, 1]

    swapped_predictions = (
        swapped_probabilities >= 0.5
    ).astype(int)

    # The expected reversed prediction is the opposite
    # of the original Team 1 prediction.
    expected_swapped_predictions = 1 - original_predictions

    # -----------------------------------------------------
    # ROBUSTNESS METRICS
    # -----------------------------------------------------

    probability_errors = np.abs(
        original_probabilities
        + swapped_probabilities
        - 1
    )

    prediction_consistency = (
        swapped_predictions == expected_swapped_predictions
    )

    original_accuracy = accuracy_score(
        y_test,
        original_predictions,
    )

    swapped_accuracy = accuracy_score(
        1 - y_test,
        swapped_predictions,
    )

    original_balanced_accuracy = balanced_accuracy_score(
        y_test,
        original_predictions,
    )

    swapped_balanced_accuracy = balanced_accuracy_score(
        1 - y_test,
        swapped_predictions,
    )

    original_auc = roc_auc_score(
        y_test,
        original_probabilities,
    )

    swapped_auc = roc_auc_score(
        1 - y_test,
        swapped_probabilities,
    )

    # -----------------------------------------------------
    # SAVE MATCH-LEVEL RESULTS
    # -----------------------------------------------------

    comparison = pd.DataFrame({
        "match_id": test["match_id"].values,
        "match_date": test["match_date"].values,
        "original_team1": test["team1"].values,
        "original_team2": test["team2"].values,
        "actual_team1_won": y_test.values,
        "original_team1_win_probability": original_probabilities,
        "reversed_team1_win_probability": swapped_probabilities,
        "original_prediction": original_predictions,
        "reversed_prediction": swapped_predictions,
        "probability_symmetry_error": probability_errors,
        "prediction_order_consistent": prediction_consistency,
    })

    comparison.to_csv(
        OUTPUT_DIR / "match_level_comparison.csv",
        index=False,
    )

    # -----------------------------------------------------
    # SUMMARY
    # -----------------------------------------------------

    summary = {
        "test_matches": len(test),
        "original_accuracy": original_accuracy,
        "reversed_accuracy": swapped_accuracy,
        "original_balanced_accuracy": original_balanced_accuracy,
        "reversed_balanced_accuracy": swapped_balanced_accuracy,
        "original_roc_auc": original_auc,
        "reversed_roc_auc": swapped_auc,
        "prediction_order_consistency": prediction_consistency.mean(),
        "mean_probability_symmetry_error": probability_errors.mean(),
        "median_probability_symmetry_error": np.median(probability_errors),
        "maximum_probability_symmetry_error": probability_errors.max(),
    }

    summary_df = pd.DataFrame([
        {"metric": key, "value": value}
        for key, value in summary.items()
    ])

    summary_df.to_csv(
        OUTPUT_DIR / "robustness_summary.csv",
        index=False,
    )

    # -----------------------------------------------------
    # DISPLAY
    # -----------------------------------------------------

    print("\nORIGINAL TEST PERFORMANCE:")
    print(f"Accuracy: {original_accuracy:.4f}")
    print(f"Balanced accuracy: {original_balanced_accuracy:.4f}")
    print(f"ROC-AUC: {original_auc:.4f}")

    print("\nREVERSED TEST PERFORMANCE:")
    print(f"Accuracy: {swapped_accuracy:.4f}")
    print(f"Balanced accuracy: {swapped_balanced_accuracy:.4f}")
    print(f"ROC-AUC: {swapped_auc:.4f}")

    print("\nTEAM-ORDER ROBUSTNESS:")
    print(
        "Prediction consistency:",
        f"{prediction_consistency.mean():.2%}"
    )
    print(
        "Mean probability symmetry error:",
        f"{probability_errors.mean():.4f}"
    )
    print(
        "Median probability symmetry error:",
        f"{np.median(probability_errors):.4f}"
    )
    print(
        "Maximum probability symmetry error:",
        f"{probability_errors.max():.4f}"
    )

    print("\nOUTPUT FILES:")
    print(OUTPUT_DIR / "match_level_comparison.csv")
    print(OUTPUT_DIR / "robustness_summary.csv")

    print("\nTEAM-ORDER ROBUSTNESS TEST COMPLETED.")


if __name__ == "__main__":
    main()
