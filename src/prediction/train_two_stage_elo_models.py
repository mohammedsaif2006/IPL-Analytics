
from pathlib import Path
from itertools import product
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    balanced_accuracy_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    ROOT
    / "data"
    / "processed"
    / "match_features_with_elo.csv"
)

MODEL_DIR = ROOT / "models" / "two_stage_elo"
RESULT_DIR = ROOT / "results" / "two_stage_elo"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TARGET = "team1_won"
DATE_COLUMN = "match_date"

THRESHOLDS = np.round(
    np.arange(0.30, 0.701, 0.025),
    3
)


# ============================================================
# 2. DATASET FEATURES
# ============================================================

HISTORICAL_NUMERIC = [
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

ELO_NUMERIC = [
    "team1_elo_before",
    "team2_elo_before",
    "elo_difference",
]

CATEGORICAL = [
    "team1",
    "team2",
    "venue",
    "city",
    "season",
]

POST_TOSS_NUMERIC = [
    "toss_winner_is_team1",
]

POST_TOSS_CATEGORICAL = [
    "toss_decision",
]


# ============================================================
# 3. CHRONOLOGICAL DATA SPLITTING
# ============================================================

def chronological_split(df):

    unique_dates = np.sort(
        df[DATE_COLUMN].dropna().unique()
    )

    train_end = int(len(unique_dates) * 0.64)
    validation_end = int(len(unique_dates) * 0.80)

    train_dates = unique_dates[:train_end]

    validation_dates = unique_dates[
        train_end:validation_end
    ]

    test_dates = unique_dates[
        validation_end:
    ]

    train = df[
        df[DATE_COLUMN].isin(train_dates)
    ].copy()

    validation = df[
        df[DATE_COLUMN].isin(validation_dates)
    ].copy()

    test = df[
        df[DATE_COLUMN].isin(test_dates)
    ].copy()

    return train, validation, test


# ============================================================
# 4. PREPROCESSING PIPELINE
# ============================================================

def make_pipeline(
    numeric_features,
    categorical_features,
    estimator
):

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        ),
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "onehot",
            OneHotEncoder(handle_unknown="ignore")
        ),
    ])

    preprocessing = ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            numeric_features
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        ),
    ])

    return Pipeline([
        ("preprocessing", preprocessing),
        ("model", estimator),
    ])


# ============================================================
# 5. BUILD MODELS
# ============================================================

def build_estimator(
    model_type,
    numeric_features,
    categorical_features,
    best_params=None
):

    params = best_params or {}

    if model_type == "decision_tree":

        estimator = DecisionTreeClassifier(
            max_depth=params.get("max_depth", 5),

            min_samples_leaf=params.get(
                "min_samples_leaf", 10
            ),

            min_samples_split=params.get(
                "min_samples_split", 20
            ),

            class_weight=params.get(
                "class_weight", "balanced"
            ),

            random_state=RANDOM_STATE,
        )

    elif model_type == "knn":

        estimator = KNeighborsClassifier(
            n_neighbors=params.get(
                "n_neighbors", 15
            ),

            weights=params.get(
                "weights", "distance"
            ),

            metric="minkowski",

            p=params.get("p", 2),
        )

    else:

        raise ValueError(
            f"Unknown model type: {model_type}"
        )

    return make_pipeline(
        numeric_features,
        categorical_features,
        estimator
    )


# ============================================================
# 6. METRICS
# ============================================================

def calculate_metrics(
    y_true,
    probabilities,
    threshold=0.5
):

    predictions = (
        np.asarray(probabilities) >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    balanced_accuracy = balanced_accuracy_score(
        y_true,
        predictions
    )

    roc_auc = (
        roc_auc_score(y_true, probabilities)
        if len(np.unique(y_true)) == 2
        else np.nan
    )

    return {
        "accuracy": accuracy_score(
            y_true,
            predictions
        ),

        "precision": precision_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "recall": recall_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "specificity": specificity,

        "balanced_accuracy": balanced_accuracy,

        "f1": f1_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "roc_auc": roc_auc,

        "predictions": predictions,

        "probabilities": np.asarray(probabilities),

        "threshold": float(threshold),

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def evaluate(
    model,
    X,
    y,
    threshold=0.5
):

    probabilities = model.predict_proba(X)[:, 1]

    return calculate_metrics(
        y,
        probabilities,
        threshold
    )


# ============================================================
# 7. VALIDATION-BASED THRESHOLD OPTIMIZATION
# ============================================================

def optimize_threshold(
    y_true,
    probabilities
):

    results = []

    for threshold in THRESHOLDS:

        result = calculate_metrics(
            y_true,
            probabilities,
            threshold
        )

        results.append({
            "threshold": float(threshold),

            "accuracy": result["accuracy"],

            "precision": result["precision"],

            "recall": result["recall"],

            "specificity": result["specificity"],

            "balanced_accuracy": (
                result["balanced_accuracy"]
            ),

            "f1": result["f1"],

            "roc_auc": result["roc_auc"],

            "tn": result["tn"],
            "fp": result["fp"],
            "fn": result["fn"],
            "tp": result["tp"],
        })

    results_df = pd.DataFrame(results)

    # Highest priority:
    # 1. Balanced accuracy
    # 2. Ordinary accuracy
    # 3. F1 score
    # 4. Closest threshold to 0.5

    results_df["distance_from_0_5"] = (
        results_df["threshold"] - 0.5
    ).abs()

    results_df = results_df.sort_values(
        by=[
            "balanced_accuracy",
            "accuracy",
            "f1",
            "distance_from_0_5",
        ],
        ascending=[
            False,
            False,
            False,
            True,
        ]
    ).reset_index(drop=True)

    best_threshold = float(
        results_df.iloc[0]["threshold"]
    )

    return best_threshold, results_df


# ============================================================
# 8. HYPERPARAMETER TUNING
# ============================================================

def tune_model(
    model_type,
    X_train,
    y_train,
    X_validation,
    y_validation,
    numeric_features,
    categorical_features
):

    if model_type == "decision_tree":

        configurations = [
            {
                "max_depth": depth,
                "min_samples_leaf": leaf,
                "min_samples_split": split,
                "class_weight": weight,
            }

            for depth, leaf, split, weight in product(
                [3, 5, 7, None],
                [5, 10, 20],
                [10, 20, 30],
                [None, "balanced"],
            )
        ]

    elif model_type == "knn":

        configurations = [
            {
                "n_neighbors": neighbors,
                "weights": weight,
                "p": p,
            }

            for neighbors, weight, p in product(
                [5, 9, 15, 21, 31],
                ["uniform", "distance"],
                [1, 2],
            )
        ]

    else:

        raise ValueError(model_type)

    best_accuracy = -1
    best_params = None

    for params in configurations:

        model = build_estimator(
            model_type,
            numeric_features,
            categorical_features,
            params
        )

        model.fit(
            X_train,
            y_train
        )

        result = evaluate(
            model,
            X_validation,
            y_validation
        )

        if result["accuracy"] > best_accuracy:

            best_accuracy = result["accuracy"]

            best_params = params.copy()

    return best_params, best_accuracy


# ============================================================
# 9. DATE-GROUPED CHRONOLOGICAL OOF PREDICTIONS
# ============================================================

def date_grouped_oof_predictions(
    X,
    y,
    dates,
    numeric_features,
    categorical_features,
    model_type,
    best_params,
    n_splits=5
):

    date_series = pd.Series(
        pd.to_datetime(dates).to_numpy(),
        index=np.arange(len(X))
    )

    unique_dates = np.sort(
        date_series.unique()
    )

    # First date block is the initial training warm-up.
    date_blocks = np.array_split(
        unique_dates,
        n_splits + 1
    )

    oof_predictions = np.full(
        len(X),
        np.nan,
        dtype=float
    )

    print(
        f"\nOOF unique training dates: "
        f"{len(unique_dates)}"
    )

    for fold in range(1, len(date_blocks)):

        validation_dates = date_blocks[fold]

        if len(validation_dates) == 0:
            continue

        first_validation_date = validation_dates[0]

        train_mask = (
            date_series < first_validation_date
        ).to_numpy()

        validation_mask = (
            date_series.isin(validation_dates)
        ).to_numpy()

        train_indices = np.flatnonzero(
            train_mask
        )

        validation_indices = np.flatnonzero(
            validation_mask
        )

        if (
            len(train_indices) == 0
            or len(validation_indices) == 0
        ):

            print(
                f"OOF fold {fold}: skipped - empty split"
            )

            continue

        X_fold_train = X.iloc[
            train_indices
        ]

        y_fold_train = y.iloc[
            train_indices
        ]

        X_fold_validation = X.iloc[
            validation_indices
        ]

        if y_fold_train.nunique() < 2:

            print(
                f"OOF fold {fold}: skipped - "
                "only one training class"
            )

            continue

        model = build_estimator(
            model_type,
            numeric_features,
            categorical_features,
            best_params
        )

        model.fit(
            X_fold_train,
            y_fold_train
        )

        probabilities = model.predict_proba(
            X_fold_validation
        )[:, 1]

        oof_predictions[
            validation_indices
        ] = probabilities

        print(
            f"OOF fold {fold}: "
            f"train={len(train_indices)}, "
            f"validation={len(validation_indices)}, "
            f"predictions={len(probabilities)}"
        )

    valid_count = int(
        np.isfinite(oof_predictions).sum()
    )

    print(
        f"OOF completed: {valid_count}/{len(X)} "
        "usable predictions"
    )

    return oof_predictions


# ============================================================
# 10. SAVE METRICS AND CONFUSION MATRICES
# ============================================================

def save_result(
    stage,
    model_name,
    evaluation_split,
    result,
    y_true
):

    row = {
        "stage": stage,
        "model": model_name,
        "evaluation_split": evaluation_split,

        "threshold": result["threshold"],

        "accuracy": result["accuracy"],
        "precision": result["precision"],
        "recall": result["recall"],
        "specificity": result["specificity"],
        "balanced_accuracy": result["balanced_accuracy"],
        "f1": result["f1"],
        "roc_auc": result["roc_auc"],

        "tn": result["tn"],
        "fp": result["fp"],
        "fn": result["fn"],
        "tp": result["tp"],
    }

    metrics_file = (
        RESULT_DIR / "elo_model_metrics.csv"
    )

    new_row = pd.DataFrame([row])

    if metrics_file.exists():

        old = pd.read_csv(metrics_file)

        old = old[
            ~(
                (old["stage"] == stage)
                & (old["model"] == model_name)
                & (
                    old["evaluation_split"]
                    == evaluation_split
                )
            )
        ]

        combined = pd.concat(
            [old, new_row],
            ignore_index=True
        )

    else:

        combined = new_row

    combined.to_csv(
        metrics_file,
        index=False
    )

    # Save confusion matrices for both validation
    # and test evaluations.

    matrix = confusion_matrix(
        y_true,
        result["predictions"],
        labels=[0, 1]
    )

    matrix_file = (
        f"{stage}_{model_name}_"
        f"{evaluation_split}_confusion_matrix.csv"
    )

    pd.DataFrame(
        matrix,
        index=["actual_0", "actual_1"],
        columns=["predicted_0", "predicted_1"]
    ).to_csv(
        RESULT_DIR / matrix_file
    )


# ============================================================
# 11. TRAIN AND EVALUATE ONE STAGE
# ============================================================

def run_stage(
    stage_name,
    train,
    validation,
    test
):

    print("\n" + "=" * 70)

    print(
        f"{stage_name.upper()} MODEL EXPERIMENT"
    )

    print("=" * 70)

    numeric_features = (
        HISTORICAL_NUMERIC + ELO_NUMERIC
    )

    categorical_features = CATEGORICAL.copy()

    if stage_name == "post_toss":

        numeric_features += POST_TOSS_NUMERIC

        categorical_features += (
            POST_TOSS_CATEGORICAL
        )

    all_features = (
        numeric_features + categorical_features
    )

    X_train = train[all_features]
    y_train = train[TARGET].astype(int)

    X_validation = validation[all_features]
    y_validation = validation[TARGET].astype(int)

    X_test = test[all_features]
    y_test = test[TARGET].astype(int)

    # --------------------------------------------------------
    # A. TUNE BASE MODELS
    # --------------------------------------------------------

    selected_parameters = {}

    for model_type in [
        "decision_tree",
        "knn"
    ]:

        print(
            f"\nTuning {model_type}..."
        )

        params, accuracy = tune_model(
            model_type,
            X_train,
            y_train,
            X_validation,
            y_validation,
            numeric_features,
            categorical_features
        )

        selected_parameters[model_type] = params

        print(
            "Selected parameters:",
            params
        )

        print(
            f"Validation accuracy: {accuracy:.4f}"
        )

    # --------------------------------------------------------
    # B. SAVE BASE MODEL VALIDATION METRICS
    # --------------------------------------------------------

    validation_models = {}

    for model_type, params in (
        selected_parameters.items()
    ):

        model = build_estimator(
            model_type,
            numeric_features,
            categorical_features,
            params
        )

        model.fit(
            X_train,
            y_train
        )

        validation_models[model_type] = model

        result = evaluate(
            model,
            X_validation,
            y_validation
        )

        save_result(
            stage_name,
            model_type,
            "validation",
            result,
            y_validation
        )

    # --------------------------------------------------------
    # C. GENERATE DATE-GROUPED OOF PREDICTIONS
    # --------------------------------------------------------

    print(
        "\nGenerating date-grouped OOF predictions..."
    )

    dates = pd.to_datetime(
        train[DATE_COLUMN]
    ).to_numpy()

    oof_dt = date_grouped_oof_predictions(
        X_train,
        y_train,
        dates,
        numeric_features,
        categorical_features,
        "decision_tree",
        selected_parameters["decision_tree"]
    )

    oof_knn = date_grouped_oof_predictions(
        X_train,
        y_train,
        dates,
        numeric_features,
        categorical_features,
        "knn",
        selected_parameters["knn"]
    )

    valid_oof = (
        np.isfinite(oof_dt)
        & np.isfinite(oof_knn)
    )

    valid_count = int(
        valid_oof.sum()
    )

    if valid_count < 30:

        raise ValueError(
            f"Insufficient valid OOF predictions: "
            f"{valid_count}. "
            "Hybrid model cannot be trained."
        )

    meta_X = np.column_stack([
        oof_dt[valid_oof],
        oof_knn[valid_oof]
    ])

    meta_y = y_train.iloc[
        np.flatnonzero(valid_oof)
    ]

    if meta_y.nunique() < 2:

        raise ValueError(
            "OOF target contains only one class."
        )

    meta_model = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE
    )

    meta_model.fit(
        meta_X,
        meta_y
    )

    print(
        f"\nMeta-model trained on "
        f"{valid_count} OOF samples."
    )

    # --------------------------------------------------------
    # D. GENERATE VALIDATION HYBRID PROBABILITIES
    #
    # Important:
    # These base models are fitted on TRAIN ONLY.
    # Validation labels are not used to train the base models.
    # --------------------------------------------------------

    print(
        "\nGenerating validation hybrid probabilities..."
    )

    validation_dt_probabilities = (
        validation_models["decision_tree"]
        .predict_proba(X_validation)[:, 1]
    )

    validation_knn_probabilities = (
        validation_models["knn"]
        .predict_proba(X_validation)[:, 1]
    )

    validation_meta_X = np.column_stack([
        validation_dt_probabilities,
        validation_knn_probabilities
    ])

    validation_hybrid_probabilities = (
        meta_model.predict_proba(
            validation_meta_X
        )[:, 1]
    )

    # --------------------------------------------------------
    # E. OPTIMIZE THRESHOLD USING VALIDATION ONLY
    # --------------------------------------------------------

    print(
        "\nOptimizing hybrid threshold "
        "using validation data only..."
    )

    best_threshold, threshold_results = (
        optimize_threshold(
            y_validation,
            validation_hybrid_probabilities
        )
    )

    threshold_file = (
        RESULT_DIR /
        f"{stage_name}_threshold_analysis.csv"
    )

    threshold_results.to_csv(
        threshold_file,
        index=False
    )

    print("\nVALIDATION THRESHOLD COMPARISON")

    print(
        threshold_results[
            [
                "threshold",
                "accuracy",
                "precision",
                "recall",
                "specificity",
                "balanced_accuracy",
                "f1",
            ]
        ].to_string(index=False)
    )

    print(
        f"\nSelected validation threshold: "
        f"{best_threshold:.3f}"
    )

    # Record the validation result at the selected threshold.
    validation_hybrid_result = calculate_metrics(
        y_validation,
        validation_hybrid_probabilities,
        best_threshold
    )

    save_result(
        stage_name,
        "hybrid_stacking",
        "validation",
        validation_hybrid_result,
        y_validation
    )

    # --------------------------------------------------------
    # F. REFIT BASE MODELS ON TRAIN + VALIDATION
    # --------------------------------------------------------

    print(
        "\nRefitting base models on "
        "training + validation data..."
    )

    development = pd.concat(
        [train, validation],
        ignore_index=True
    ).sort_values(
        [DATE_COLUMN, "match_id"]
    ).reset_index(drop=True)

    X_development = development[
        all_features
    ]

    y_development = development[
        TARGET
    ].astype(int)

    final_models = {}

    for model_type, params in (
        selected_parameters.items()
    ):

        model = build_estimator(
            model_type,
            numeric_features,
            categorical_features,
            params
        )

        model.fit(
            X_development,
            y_development
        )

        final_models[model_type] = model

        joblib.dump(
            model,
            MODEL_DIR /
            f"{stage_name}_{model_type}.joblib"
        )

    # --------------------------------------------------------
    # G. TEST EVALUATION FOR BASE MODELS
    # --------------------------------------------------------

    print(
        "\nEvaluating base models on untouched test data..."
    )

    for model_type, model in (
        final_models.items()
    ):

        result = evaluate(
            model,
            X_test,
            y_test
        )

        save_result(
            stage_name,
            model_type,
            "test",
            result,
            y_test
        )

        print(
            f"{model_type}: "
            f"accuracy={result['accuracy']:.4f}, "
            f"balanced_accuracy="
            f"{result['balanced_accuracy']:.4f}"
        )

    # --------------------------------------------------------
    # H. TEST HYBRID STACKING MODEL
    #
    # Apply the threshold selected using validation only.
    # Do not optimize it using test labels.
    # --------------------------------------------------------

    print(
        "\nEvaluating hybrid model on untouched test data..."
    )

    dt_probabilities = (
        final_models["decision_tree"]
        .predict_proba(X_test)[:, 1]
    )

    knn_probabilities = (
        final_models["knn"]
        .predict_proba(X_test)[:, 1]
    )

    test_meta_X = np.column_stack([
        dt_probabilities,
        knn_probabilities
    ])

    hybrid_probabilities = (
        meta_model.predict_proba(
            test_meta_X
        )[:, 1]
    )

    hybrid_result = calculate_metrics(
        y_test,
        hybrid_probabilities,
        best_threshold
    )

    save_result(
        stage_name,
        "hybrid_stacking",
        "test",
        hybrid_result,
        y_test
    )

    print(
        "\nHYBRID TEST RESULTS"
    )

    print(
        f"Threshold: {best_threshold:.3f}"
    )

    print(
        f"Accuracy: {hybrid_result['accuracy']:.4f}"
    )

    print(
        f"Precision: {hybrid_result['precision']:.4f}"
    )

    print(
        f"Recall: {hybrid_result['recall']:.4f}"
    )

    print(
        f"Specificity: {hybrid_result['specificity']:.4f}"
    )

    print(
        f"Balanced accuracy: "
        f"{hybrid_result['balanced_accuracy']:.4f}"
    )

    print(
        f"F1 score: {hybrid_result['f1']:.4f}"
    )

    print(
        f"ROC-AUC: {hybrid_result['roc_auc']:.4f}"
    )

    print(
        "\nConfusion matrix:"
    )

    print(
        confusion_matrix(
            y_test,
            hybrid_result["predictions"],
            labels=[0, 1]
        )
    )

    # --------------------------------------------------------
    # I. SAVE HYBRID MODEL PACKAGE
    # --------------------------------------------------------

    hybrid_package = {
        "decision_tree": final_models[
            "decision_tree"
        ],

        "knn": final_models[
            "knn"
        ],

        "meta_model": meta_model,

        "features": all_features,

        "numeric_features": numeric_features,

        "categorical_features": categorical_features,

        "selected_parameters": selected_parameters,

        "selected_threshold": best_threshold,

        "threshold_selection_metric": "balanced_accuracy",

        "stage": stage_name,
    }

    joblib.dump(
        hybrid_package,
        MODEL_DIR /
        f"{stage_name}_hybrid_stacking.joblib"
    )

    # --------------------------------------------------------
    # J. SAVE PARAMETERS AND THRESHOLD METADATA
    # --------------------------------------------------------

    with open(
        RESULT_DIR /
        f"{stage_name}_parameters.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            selected_parameters,
            file,
            indent=4
        )

    threshold_metadata = {
        "stage": stage_name,

        "selected_threshold": best_threshold,

        "selection_method": "validation_balanced_accuracy",

        "threshold_candidates": THRESHOLDS.tolist(),

        "validation_metrics_at_selected_threshold": {
            key: float(validation_hybrid_result[key])
            for key in [
                "accuracy",
                "precision",
                "recall",
                "specificity",
                "balanced_accuracy",
                "f1",
                "roc_auc",
            ]
        },

        "test_metrics_at_selected_threshold": {
            key: float(hybrid_result[key])
            for key in [
                "accuracy",
                "precision",
                "recall",
                "specificity",
                "balanced_accuracy",
                "f1",
                "roc_auc",
            ]
        },
    }

    with open(
        RESULT_DIR /
        f"{stage_name}_threshold.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            threshold_metadata,
            file,
            indent=4
        )

    print(
        f"\nSaved threshold analysis: {threshold_file}"
    )

    print(
        f"Saved threshold metadata: "
        f"{RESULT_DIR / f'{stage_name}_threshold.json'}"
    )

    print(
        f"\n{stage_name.upper()} experiment completed."
    )


# ============================================================
# 12. MAIN
# ============================================================

def main():

    print("=" * 70)

    print(
        "IPL TWO-STAGE ELO-ENHANCED MODEL TRAINING"
    )

    print("=" * 70)

    if not DATA_FILE.exists():

        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )

    df = pd.read_csv(DATA_FILE)

    required_columns = (
        HISTORICAL_NUMERIC
        + ELO_NUMERIC
        + CATEGORICAL
        + POST_TOSS_NUMERIC
        + POST_TOSS_CATEGORICAL
        + [
            TARGET,
            DATE_COLUMN,
            "match_id"
        ]
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            "Missing columns: "
            + ", ".join(missing_columns)
        )

    # --------------------------------------------------------
    # Validate and clean dates
    # --------------------------------------------------------

    df[DATE_COLUMN] = pd.to_datetime(
        df[DATE_COLUMN],
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            DATE_COLUMN,
            TARGET
        ]
    ).copy()

    df[TARGET] = pd.to_numeric(
        df[TARGET],
        errors="coerce"
    )

    df = df.dropna(
        subset=[TARGET]
    ).copy()

    if not set(
        df[TARGET].unique()
    ).issubset({0, 1}):

        raise ValueError(
            "Target must contain only 0 and 1."
        )

    df[TARGET] = df[TARGET].astype(int)

    if df["match_id"].duplicated().any():

        raise ValueError(
            "Duplicate match IDs detected."
        )

    if df.empty:

        raise ValueError(
            "No valid match records remain."
        )

    if df[TARGET].nunique() < 2:

        raise ValueError(
            "Dataset target contains only one class."
        )

    df = df.sort_values(
        [DATE_COLUMN, "match_id"]
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # Chronological split
    # --------------------------------------------------------

    train, validation, test = (
        chronological_split(df)
    )

    if min(
        len(train),
        len(validation),
        len(test)
    ) == 0:

        raise ValueError(
            "An empty chronological split was created."
        )

    for name, part in [
        ("TRAIN", train),
        ("VALIDATION", validation),
        ("TEST", test)
    ]:

        if part[TARGET].nunique() < 2:

            raise ValueError(
                f"{name} split contains only one target class."
            )

    # --------------------------------------------------------
    # Split report
    # --------------------------------------------------------

    print("\nDATASET SPLIT")

    for name, part in [
        ("TRAIN", train),
        ("VALIDATION", validation),
        ("TEST", test)
    ]:

        print(
            f"{name}: {len(part)} matches | "
            f"{part[DATE_COLUMN].min().date()} to "
            f"{part[DATE_COLUMN].max().date()} | "
            f"Team 1 wins: "
            f"{int(part[TARGET].sum())} | "
            f"Team 2 wins: "
            f"{int((part[TARGET] == 0).sum())}"
        )

    train_dates = set(
        train[DATE_COLUMN].unique()
    )

    validation_dates = set(
        validation[DATE_COLUMN].unique()
    )

    test_dates = set(
        test[DATE_COLUMN].unique()
    )

    print("\nSAME-DATE SPLIT VERIFICATION")

    print(
        "Train/validation overlap:",
        len(train_dates & validation_dates)
    )

    print(
        "Validation/test overlap:",
        len(validation_dates & test_dates)
    )

    print(
        "Train/test overlap:",
        len(train_dates & test_dates)
    )

    if (
        train_dates & validation_dates
        or validation_dates & test_dates
        or train_dates & test_dates
    ):

        raise ValueError(
            "Date leakage detected between data splits."
        )

    # --------------------------------------------------------
    # Baseline
    # --------------------------------------------------------

    majority_accuracy = (
        test[TARGET]
        .value_counts(normalize=True)
        .max()
    )

    print("\nTEST BASELINE")

    print(
        f"Majority-class accuracy: "
        f"{majority_accuracy:.4f}"
    )

    # --------------------------------------------------------
    # Run pre-toss and post-toss experiments
    # --------------------------------------------------------

    run_stage(
        "pre_toss",
        train,
        validation,
        test
    )

    run_stage(
        "post_toss",
        train,
        validation,
        test
    )

    # --------------------------------------------------------
    # Final test results only
    # --------------------------------------------------------

    metrics_file = (
        RESULT_DIR / "elo_model_metrics.csv"
    )

    metrics = pd.read_csv(
        metrics_file
    )

    test_metrics = metrics[
        metrics["evaluation_split"] == "test"
    ].copy()

    test_metrics = test_metrics.sort_values(
        by=[
            "accuracy",
            "balanced_accuracy",
        ],
        ascending=False
    )

    print("\n" + "=" * 70)

    print(
        "FINAL RESULTS - UNTOUCHED TEST SET"
    )

    print("=" * 70)

    display_columns = [
        "stage",
        "model",
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "balanced_accuracy",
        "f1",
        "roc_auc",
    ]

    print(
        test_metrics[
            display_columns
        ].to_string(index=False)
    )

    # Best model by ordinary accuracy.
    best_accuracy = test_metrics.iloc[0]

    # Best model by balanced accuracy.
    best_balanced = test_metrics.sort_values(
        "balanced_accuracy",
        ascending=False
    ).iloc[0]

    print("\nBEST MODEL BY ACCURACY")

    print(
        f"Stage: {best_accuracy['stage']}"
    )

    print(
        f"Model: {best_accuracy['model']}"
    )

    print(
        f"Accuracy: {best_accuracy['accuracy']:.4f}"
    )

    print("\nBEST MODEL BY BALANCED ACCURACY")

    print(
        f"Stage: {best_balanced['stage']}"
    )

    print(
        f"Model: {best_balanced['model']}"
    )

    print(
        f"Balanced accuracy: "
        f"{best_balanced['balanced_accuracy']:.4f}"
    )

    print("\nBASELINE COMPARISON")

    print(
        f"Majority baseline: {majority_accuracy:.4f}"
    )

    print(
        f"Best model accuracy: "
        f"{best_accuracy['accuracy']:.4f}"
    )

    print(
        f"Difference: "
        f"{best_accuracy['accuracy'] - majority_accuracy:+.4f}"
    )

    print("\nOUTPUT LOCATIONS")

    print(
        "Models:",
        MODEL_DIR
    )

    print(
        "Results:",
        RESULT_DIR
    )

    print(
        "\nELO-ENHANCED TRAINING COMPLETED"
    )


if __name__ == "__main__":
    main()
