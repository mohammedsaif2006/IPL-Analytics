
"""
IPL Analytics - Advanced Model Comparison

Phase 13:
- Compare multiple classification models.
- Use chronological train/validation/test splits.
- Select the model using validation balanced accuracy.
- Use ROC-AUC as a tie-breaker.
- Evaluate the test set retrospectively only.
- Save comparison results and the selected model.

Note:
The test set has already been examined in earlier experiments.
Test metrics are retrospective and must not be used for model selection.
"""

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
)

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


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = (
    ROOT_DIR
    / "data"
    / "processed"
    / "match_features_engineered.csv"
)

CONFIG_FILE = (
    ROOT_DIR
    / "results"
    / "engineered_feature_experiment"
    / "selected_configurations.json"
)

OUTPUT_DIR = (
    ROOT_DIR
    / "results"
    / "advanced_model_comparison"
)

MODEL_DIR = ROOT_DIR / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. CHRONOLOGICAL SPLIT DATES
# ============================================================

TRAIN_END = pd.Timestamp("2019-04-19")
VALIDATION_END = pd.Timestamp("2022-04-08")


# ============================================================
# 3. PRE-MATCH FEATURES
# ============================================================

FEATURES = [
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
    "team1_elo_before",
    "team2_elo_before",
    "elo_difference",
    "team1_elo_expected_win_probability",
    "historical_win_rate_difference",
    "historical_wins_difference",
    "matches_played_difference",
    "recent_form_difference",
    "recent_wins_difference",
    "h2h_win_rate_difference",
    "h2h_wins_difference",
    "venue_win_rate_difference",
    "venue_experience_difference",
    "average_team_elo",
]


TARGET = "team1_won"


# ============================================================
# 4. LOAD AND VALIDATE DATA
# ============================================================

def load_data():

    print("\n" + "=" * 65)
    print("LOADING IPL MATCH DATA")
    print("=" * 65)

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )

    df = pd.read_csv(DATA_FILE)

    required_columns = (
        FEATURES + [TARGET, "match_date", "match_id"]
    )

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df["match_date"] = pd.to_datetime(
        df["match_date"],
        errors="coerce"
    )

    df[TARGET] = pd.to_numeric(
        df[TARGET],
        errors="coerce"
    )

    df = df.dropna(
        subset=["match_date", TARGET, "match_id"]
    ).copy()

    if not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError(
            "Target column must contain only 0 and 1."
        )

    df[TARGET] = df[TARGET].astype(int)

    df = df.sort_values(
        ["match_date", "match_id"]
    ).reset_index(drop=True)

    # Ensure every selected feature is numeric.
    for column in FEATURES:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    print(f"Dataset shape: {df.shape}")
    print(f"Total matches: {len(df)}")
    print(f"Features: {len(FEATURES)}")
    print(
        "Date range:",
        df["match_date"].min().date(),
        "to",
        df["match_date"].max().date()
    )

    print("\nTarget distribution:")
    print(df[TARGET].value_counts().sort_index())

    return df


# ============================================================
# 5. CHRONOLOGICAL DATA SPLIT
# ============================================================

def split_data(df):

    train_df = df[
        df["match_date"] <= TRAIN_END
    ].copy()

    validation_df = df[
        (df["match_date"] > TRAIN_END)
        & (df["match_date"] <= VALIDATION_END)
    ].copy()

    test_df = df[
        df["match_date"] > VALIDATION_END
    ].copy()

    if min(
        len(train_df),
        len(validation_df),
        len(test_df)
    ) == 0:
        raise ValueError(
            "One or more chronological data splits are empty."
        )

    print("\n" + "=" * 65)
    print("CHRONOLOGICAL DATA SPLIT")
    print("=" * 65)

    for name, part in [
        ("Training", train_df),
        ("Validation", validation_df),
        ("Test", test_df),
    ]:
        print(
            f"{name:12s}: {len(part):4d} matches | "
            f"{part['match_date'].min().date()} "
            f"to {part['match_date'].max().date()}"
        )

    return train_df, validation_df, test_df


# ============================================================
# 6. MODEL CANDIDATES
# ============================================================

def build_candidates():

    candidates = {}

    # Benchmark Decision Tree
    candidates["DecisionTree_Benchmark"] = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", DecisionTreeClassifier(
            max_depth=4,
            min_samples_leaf=10,
            min_samples_split=10,
            class_weight="balanced",
            random_state=42
        ))
    ])

    # Logistic Regression
    candidates["LogisticRegression"] = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ))
    ])

    # Random Forest
    candidates["RandomForest"] = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=8,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ])

    # Extra Trees
    candidates["ExtraTrees"] = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", ExtraTreesClassifier(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=8,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ])

    # Histogram-based Gradient Boosting
    # This is NOT GradientBoostingClassifier.
    # It is a separate estimator that was verified to import.
    candidates["HistGradientBoosting"] = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.05,
            max_leaf_nodes=10,
            l2_regularization=1.0,
            random_state=42
        ))
    ])

    return candidates


# ============================================================
# 7. METRIC CALCULATION
# ============================================================

def calculate_metrics(model, X, y):

    predictions = model.predict(X)

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)[:, 1]
    else:
        probabilities = None

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    metrics = {
        "accuracy": accuracy_score(y, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            y, predictions
        ),
        "precision": precision_score(
            y, predictions, zero_division=0
        ),
        "recall": recall_score(
            y, predictions, zero_division=0
        ),
        "specificity": specificity,
        "f1": f1_score(
            y, predictions, zero_division=0
        ),
        "roc_auc": (
            roc_auc_score(y, probabilities)
            if probabilities is not None
            and len(np.unique(y)) == 2
            else np.nan
        ),
    }

    return metrics


# ============================================================
# 8. TRAIN AND COMPARE MODELS
# ============================================================

def compare_models(
    candidates,
    X_train,
    y_train,
    X_validation,
    y_validation
):

    validation_results = []
    trained_models = {}

    print("\n" + "=" * 65)
    print("TRAINING AND VALIDATING MODELS")
    print("=" * 65)

    for model_name, pipeline in candidates.items():

        print(f"\nTraining: {model_name}")

        model = clone(pipeline)

        model.fit(
            X_train,
            y_train
        )

        metrics = calculate_metrics(
            model,
            X_validation,
            y_validation
        )

        trained_models[model_name] = model

        result = {
            "model": model_name,
            **metrics
        }

        validation_results.append(result)

        print(
            f"Validation accuracy: "
            f"{metrics['accuracy']:.4f}"
        )

        print(
            f"Validation balanced accuracy: "
            f"{metrics['balanced_accuracy']:.4f}"
        )

        print(
            f"Validation F1: "
            f"{metrics['f1']:.4f}"
        )

        print(
            f"Validation ROC-AUC: "
            f"{metrics['roc_auc']:.4f}"
        )

    results_df = pd.DataFrame(validation_results)

    results_df = results_df.sort_values(
        by=["balanced_accuracy", "roc_auc"],
        ascending=False,
        na_position="last"
    ).reset_index(drop=True)

    return results_df, trained_models


# ============================================================
# 9. RETROSPECTIVE TEST EVALUATION
# ============================================================

def evaluate_test(
    trained_models,
    X_test,
    y_test
):

    print("\n" + "=" * 65)
    print("RETROSPECTIVE TEST SET EVALUATION")
    print("=" * 65)

    print(
        "IMPORTANT: Test metrics are retrospective only. "
        "They are not used for model selection."
    )

    test_results = []

    for model_name, model in trained_models.items():

        metrics = calculate_metrics(
            model,
            X_test,
            y_test
        )

        test_results.append({
            "model": model_name,
            **metrics
        })

    results_df = pd.DataFrame(test_results)

    results_df = results_df.sort_values(
        by="balanced_accuracy",
        ascending=False
    ).reset_index(drop=True)

    return results_df


# ============================================================
# 10. MAIN EXECUTION
# ============================================================

def main():

    print("\n")
    print("#" * 65)
    print("IPL ADVANCED MODEL COMPARISON")
    print("#" * 65)

    # Load data
    df = load_data()

    # Split data
    train_df, validation_df, test_df = split_data(df)

    # Prepare features and target
    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]

    X_validation = validation_df[FEATURES]
    y_validation = validation_df[TARGET]

    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

    # Check training target classes
    if y_train.nunique() < 2:
        raise ValueError(
            "Training data must contain both target classes."
        )

    # Build models
    candidates = build_candidates()

    print(
        f"\nModels to compare: {len(candidates)}"
    )

    # Train and validate
    validation_results, trained_models = compare_models(
        candidates,
        X_train,
        y_train,
        X_validation,
        y_validation
    )

    # Save validation comparison
    validation_path = (
        OUTPUT_DIR / "validation_model_comparison.csv"
    )

    validation_results.to_csv(
        validation_path,
        index=False
    )

    # Select the model using validation only
    best_model_name = validation_results.iloc[0]["model"]

    best_model = trained_models[best_model_name]

    print("\n" + "=" * 65)
    print("SELECTED MODEL")
    print("=" * 65)

    print(f"Selected model: {best_model_name}")

    print(
        "Validation balanced accuracy:",
        round(
            validation_results.iloc[0]["balanced_accuracy"],
            4
        )
    )

    print(
        "Validation ROC-AUC:",
        round(
            validation_results.iloc[0]["roc_auc"],
            4
        )
    )

    # Save selected model
    model_path = (
        MODEL_DIR / "ipl_selected_advanced_model.joblib"
    )

    joblib.dump(
        {
            "model": best_model,
            "model_name": best_model_name,
            "features": FEATURES,
            "target": TARGET,
            "selection_metric": "validation_balanced_accuracy",
            "tie_breaker": "validation_roc_auc",
            "train_end": str(TRAIN_END.date()),
            "validation_end": str(VALIDATION_END.date()),
        },
        model_path
    )

    # Retrospective test evaluation
    test_results = evaluate_test(
        trained_models,
        X_test,
        y_test
    )

    test_path = (
        OUTPUT_DIR / "retrospective_test_metrics.csv"
    )

    test_results.to_csv(
        test_path,
        index=False
    )

    # Save summary
    summary = {
        "project": "IPL Match Win Probability Prediction",
        "experiment": "Advanced Model Comparison",
        "features_count": len(FEATURES),
        "models_compared": list(candidates.keys()),
        "split_sizes": {
            "training": len(train_df),
            "validation": len(validation_df),
            "test": len(test_df),
        },
        "split_dates": {
            "training_end": str(TRAIN_END.date()),
            "validation_end": str(VALIDATION_END.date()),
            "test_start": str(
                test_df["match_date"].min().date()
            ),
            "test_end": str(
                test_df["match_date"].max().date()
            ),
        },
        "selected_model": best_model_name,
        "selection_method": (
            "Highest validation balanced accuracy; "
            "ROC-AUC used as tie-breaker."
        ),
        "selected_validation_metrics": (
            validation_results.iloc[0].to_dict()
        ),
        "test_evaluation_note": (
            "Retrospective only. Test results were not "
            "used for model selection."
        ),
        "files": {
            "validation_results": str(validation_path),
            "test_results": str(test_path),
            "selected_model": str(model_path),
        },
    }

    summary_path = (
        OUTPUT_DIR / "advanced_model_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
            default=str
        )

    # Display final tables
    print("\n" + "=" * 65)
    print("VALIDATION MODEL COMPARISON")
    print("=" * 65)

    print(
        validation_results.to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("RETROSPECTIVE TEST RESULTS")
    print("=" * 65)

    print(
        test_results.to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("SAVED OUTPUT FILES")
    print("=" * 65)

    print(f"Validation results: {validation_path}")
    print(f"Test results:       {test_path}")
    print(f"Summary JSON:       {summary_path}")
    print(f"Selected model:     {model_path}")

    print("\nAdvanced model comparison completed.")


if __name__ == "__main__":
    main()
