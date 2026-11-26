
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    confusion_matrix,
)


# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    ROOT / "data" / "processed"
    / "match_features_engineered.csv"
)

IMPORTANCE_FILE = (
    ROOT / "results"
    / "training_feature_importance.csv"
)

RESULTS_DIR = ROOT / "results" / "engineered_feature_experiment"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# CHRONOLOGICAL SPLIT
# ---------------------------------------------------------

TRAIN_END = pd.Timestamp("2019-04-19")
VALIDATION_END = pd.Timestamp("2022-04-08")


# ---------------------------------------------------------
# COLUMNS
# ---------------------------------------------------------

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
# MODEL CANDIDATES
# ---------------------------------------------------------

DT_CONFIGS = [
    {
        "max_depth": depth,
        "min_samples_leaf": leaf,
        "min_samples_split": split,
        "class_weight": weight,
    }
    for depth in [3, 4, 5, 7, None]
    for leaf in [5, 10, 20]
    for split in [10, 20]
    for weight in [None, "balanced"]
]

KNN_CONFIGS = [
    {
        "n_neighbors": neighbors,
        "weights": weights,
        "p": p,
    }
    for neighbors in [5, 9, 15, 21, 31]
    for weights in ["uniform", "distance"]
    for p in [1, 2]
]


# ---------------------------------------------------------
# PIPELINE
# ---------------------------------------------------------

def build_pipeline(model_type, config, numeric_features):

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

    if model_type == "decision_tree":
        model = DecisionTreeClassifier(
            **config,
            random_state=42,
        )

    else:
        model = KNeighborsClassifier(
            **config,
            metric="minkowski",
            algorithm="auto",
        )

    return Pipeline([
        ("preprocessing", preprocessing),
        ("model", model),
    ])


# ---------------------------------------------------------
# METRICS
# ---------------------------------------------------------

def calculate_metrics(model, X, y):

    predictions = model.predict(X)

    probabilities = model.predict_proba(X)[:, 1]

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(
            y, predictions, zero_division=0
        ),
        "recall": recall_score(
            y, predictions, zero_division=0
        ),
        "specificity": tn / (tn + fp) if (tn + fp) else 0,
        "balanced_accuracy": balanced_accuracy_score(
            y, predictions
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


# ---------------------------------------------------------
# HYPERPARAMETER SEARCH
# ---------------------------------------------------------

def tune_model(model_type, configs, X_train, y_train,
               X_val, y_val, numeric_features):

    best_model = None
    best_config = None
    best_score = None

    for config in configs:

        model = build_pipeline(
            model_type,
            config,
            numeric_features,
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_val)

        accuracy = accuracy_score(y_val, predictions)

        balanced = balanced_accuracy_score(
            y_val, predictions
        )

        # Accuracy is primary; balanced accuracy breaks ties.
        score = (accuracy, balanced)

        if best_score is None or score > best_score:
            best_score = score
            best_model = model
            best_config = config

    return best_model, best_config, best_score


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    print("=" * 70)
    print("IPL ENGINEERED FEATURE MODEL COMPARISON")
    print("=" * 70)

    df = pd.read_csv(DATA_FILE)

    df["match_date"] = pd.to_datetime(df["match_date"])

    df = df.sort_values(
        ["match_date", "match_id"]
    ).reset_index(drop=True)

    importance = pd.read_csv(IMPORTANCE_FILE)

    # -----------------------------------------------------
    # CREATE CHRONOLOGICAL SPLITS
    # -----------------------------------------------------

    train = df[df["match_date"] <= TRAIN_END].copy()

    validation = df[
        (df["match_date"] > TRAIN_END)
        & (df["match_date"] <= VALIDATION_END)
    ].copy()

    test = df[df["match_date"] > VALIDATION_END].copy()

    print("\nDATA SPLIT:")
    print("Training:", len(train))
    print("Validation:", len(validation))
    print("Test:", len(test))

    if (len(train), len(validation), len(test)) != (728, 160, 202):
        raise ValueError(
            "Unexpected split sizes. Stop and verify dates."
        )

    if set(train["match_date"]) & set(validation["match_date"]):
        raise ValueError("Training/validation date overlap.")

    if set(validation["match_date"]) & set(test["match_date"]):
        raise ValueError("Validation/test date overlap.")

    y_train = train[TARGET].astype(int)
    y_val = validation[TARGET].astype(int)
    y_test = test[TARGET].astype(int)

    # -----------------------------------------------------
    # IDENTIFY NUMERICAL FEATURES
    # -----------------------------------------------------

    numeric_features = [
        col
        for col in train.select_dtypes(include=np.number).columns
        if col not in EXCLUDED_NUMERIC
        and col not in CATEGORICAL_FEATURES
    ]

    # Remove any post-match or original-name fields.
    numeric_features = [
        col for col in numeric_features
        if not col.endswith("_original")
    ]

    # Feature importance was calculated on training data only.
    top7 = (
        importance.sort_values("average_rank")
        ["feature"]
        .head(7)
        .tolist()
    )

    if not set(top7).issubset(set(numeric_features)):
        raise ValueError(
            "Top-ranked features do not match available numeric predictors."
        )

    top6_nonredundant = [
        col for col in top7
        if col != "team1_elo_expected_win_probability"
    ]

    feature_sets = {
        "all_features": numeric_features,
        "top_7_features": top7,
        "top_6_nonredundant": top6_nonredundant,
    }

    print("\nFEATURE SETS:")

    for name, features in feature_sets.items():
        print(f"{name}: {len(features)} numeric features")

    # -----------------------------------------------------
    # RUN EXPERIMENTS
    # -----------------------------------------------------

    results = []
    configurations = {}

    for feature_set_name, selected_numeric in feature_sets.items():

        print("\n" + "=" * 70)
        print("FEATURE SET:", feature_set_name)
        print("=" * 70)

        selected_columns = (
            selected_numeric + CATEGORICAL_FEATURES
        )

        X_train = train[selected_columns].copy()
        X_val = validation[selected_columns].copy()
        X_test = test[selected_columns].copy()

        for model_type, configs in [
            ("decision_tree", DT_CONFIGS),
            ("knn", KNN_CONFIGS),
        ]:

            print(f"\nTuning {model_type}...")

            best_model, best_config, validation_score = tune_model(
                model_type,
                configs,
                X_train,
                y_train,
                X_val,
                y_val,
                selected_numeric,
            )

            print("Best parameters:", best_config)
            print(
                "Validation accuracy:",
                round(validation_score[0], 4)
            )
            print(
                "Validation balanced accuracy:",
                round(validation_score[1], 4)
            )

            # Refit on train + validation after parameter selection.
            train_validation = pd.concat(
                [train, validation],
                ignore_index=True,
            )

            X_train_validation = train_validation[
                selected_columns
            ].copy()

            y_train_validation = (
                train_validation[TARGET].astype(int)
            )

            final_model = build_pipeline(
                model_type,
                best_config,
                selected_numeric,
            )

            final_model.fit(
                X_train_validation,
                y_train_validation,
            )

            # Test is evaluated only after all selection is complete.
            metrics = calculate_metrics(
                final_model,
                X_test,
                y_test,
            )

            row = {
                "feature_set": feature_set_name,
                "model": model_type,
                "numeric_feature_count": len(selected_numeric),
                "validation_accuracy": validation_score[0],
                "validation_balanced_accuracy": validation_score[1],
                **metrics,
            }

            results.append(row)

            configurations[
                f"{feature_set_name}_{model_type}"
            ] = {
                "features": selected_numeric,
                "parameters": best_config,
            }

            print("\nTEST RESULTS:")
            for key, value in metrics.items():
                print(f"{key}: {value}")

    # -----------------------------------------------------
    # SAVE RESULTS
    # -----------------------------------------------------

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        ["accuracy", "balanced_accuracy"],
        ascending=False,
    )

    results_df.to_csv(
        RESULTS_DIR / "model_comparison.csv",
        index=False,
    )

    with open(
        RESULTS_DIR / "selected_configurations.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            configurations,
            file,
            indent=4,
        )

    report = [
        "IPL ENGINEERED FEATURE MODEL COMPARISON",
        "=" * 70,
        "",
        "Training: 728 matches",
        "Validation: 160 matches",
        "Test: 202 matches",
        "",
        "Feature selection used training data only.",
        "Hyperparameters selected using validation accuracy.",
        "Validation balanced accuracy used as tie-breaker.",
        "Test data was not used for model or feature selection.",
        "",
        "FINAL TEST RESULTS",
        "-" * 70,
        results_df.round(4).to_string(index=False),
    ]

    (RESULTS_DIR / "experiment_report.txt").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("FINAL TEST COMPARISON")
    print("=" * 70)

    print(results_df.round(4).to_string(index=False))

    print("\nSAVED FILES:")
    print(RESULTS_DIR / "model_comparison.csv")
    print(RESULTS_DIR / "selected_configurations.json")
    print(RESULTS_DIR / "experiment_report.txt")

    print("\nEXPERIMENT COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
