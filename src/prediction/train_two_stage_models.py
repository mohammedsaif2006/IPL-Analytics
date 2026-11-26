
from pathlib import Path
from itertools import product
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid, TimeSeriesSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import json
import warnings

warnings.filterwarnings("ignore")


# ============================================================
# IPL TWO-STAGE DT + KNN EXPERIMENT
# Stage 1: Pre-toss prediction
# Stage 2: Post-toss prediction
# Core models: Decision Tree + KNN
# Hybrid: Chronological out-of-fold stacking
# Primary selection metric: Accuracy
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "data" / "processed" / "match_features_normalized.csv"

MODEL_DIR = ROOT / "models" / "two_stage"
RESULT_DIR = ROOT / "results" / "two_stage"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

TARGET = "team1_won"

NUMERIC_FEATURES = [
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

CATEGORICAL_FEATURES = [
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
# DATA SPLITTING
# ============================================================

def chronological_split(data):

    data = data.copy()

    data["match_date"] = pd.to_datetime(
        data["match_date"]
    )

    data = data.sort_values(
        ["match_date", "match_id"]
    ).reset_index(drop=True)

    dates = np.array(
        sorted(data["match_date"].unique())
    )

    n_dates = len(dates)

    train_end = int(n_dates * 0.64)
    validation_end = int(n_dates * 0.80)

    train_dates = dates[:train_end]
    validation_dates = dates[train_end:validation_end]
    test_dates = dates[validation_end:]

    train = data[
        data["match_date"].isin(train_dates)
    ].copy()

    validation = data[
        data["match_date"].isin(validation_dates)
    ].copy()

    test = data[
        data["match_date"].isin(test_dates)
    ].copy()

    print("\nCHRONOLOGICAL DATA SPLIT")
    print("-" * 60)

    for name, frame in [
        ("TRAIN", train),
        ("VALIDATION", validation),
        ("TEST", test),
    ]:
        print(
            f"{name}: {len(frame)} matches | "
            f"{frame['match_date'].min().date()} to "
            f"{frame['match_date'].max().date()}"
        )

    return train, validation, test


# ============================================================
# PREPROCESSING PIPELINE
# ============================================================

def create_preprocessor(numeric_features, categorical_features):

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])

    return preprocessor


def create_dt_pipeline(numeric_features, categorical_features, params):

    return Pipeline([
        (
            "preprocessor",
            create_preprocessor(
                numeric_features,
                categorical_features,
            ),
        ),
        (
            "model",
            DecisionTreeClassifier(
                random_state=RANDOM_STATE,
                **params,
            ),
        ),
    ])


def create_knn_pipeline(numeric_features, categorical_features, params):

    return Pipeline([
        (
            "preprocessor",
            create_preprocessor(
                numeric_features,
                categorical_features,
            ),
        ),
        (
            "model",
            KNeighborsClassifier(**params),
        ),
    ])


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, predictions, probabilities):

    return {
        "accuracy": accuracy_score(
            y_true, predictions
        ),

        "precision": precision_score(
            y_true,
            predictions,
            zero_division=0,
        ),

        "recall": recall_score(
            y_true,
            predictions,
            zero_division=0,
        ),

        "f1": f1_score(
            y_true,
            predictions,
            zero_division=0,
        ),

        "roc_auc": roc_auc_score(
            y_true,
            probabilities,
        ),
    }


def print_metrics(name, metrics):

    print(f"\n{name}")
    print("-" * 50)

    for metric, value in metrics.items():
        print(f"{metric.upper():12s}: {value:.4f}")


# ============================================================
# HYPERPARAMETER TUNING
# Validation accuracy is the primary selection metric.
# ============================================================

def tune_decision_tree(
    X_train,
    y_train,
    X_validation,
    y_validation,
    numeric_features,
    categorical_features,
):

    parameter_grid = {
        "max_depth": [3, 5, 7, None],
        "min_samples_leaf": [5, 10, 20],
        "min_samples_split": [10, 20, 30],
        "class_weight": [None, "balanced"],
    }

    best_accuracy = -1
    best_f1 = -1
    best_params = None
    best_model = None

    combinations = list(
        ParameterGrid(parameter_grid)
    )

    print(
        f"\nTuning Decision Tree: {len(combinations)} configurations"
    )

    for index, params in enumerate(combinations, start=1):

        model = create_dt_pipeline(
            numeric_features,
            categorical_features,
            params,
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_validation)

        accuracy = accuracy_score(
            y_validation,
            predictions,
        )

        f1 = f1_score(
            y_validation,
            predictions,
            zero_division=0,
        )

        if (
            accuracy > best_accuracy
            or (
                accuracy == best_accuracy
                and f1 > best_f1
            )
        ):

            best_accuracy = accuracy
            best_f1 = f1
            best_params = params.copy()
            best_model = model

        if index % 24 == 0:
            print(f"Completed {index}/{len(combinations)}")

    print("\nBest Decision Tree parameters:")
    print(best_params)
    print(f"Best validation accuracy: {best_accuracy:.4f}")

    return best_model, best_params


def tune_knn(
    X_train,
    y_train,
    X_validation,
    y_validation,
    numeric_features,
    categorical_features,
):

    parameter_grid = {
        "n_neighbors": [5, 9, 15, 21, 31],
        "weights": ["uniform", "distance"],
        "p": [1, 2],
        "metric": ["minkowski"],
    }

    best_accuracy = -1
    best_f1 = -1
    best_params = None
    best_model = None

    combinations = list(
        ParameterGrid(parameter_grid)
    )

    print(
        f"\nTuning KNN: {len(combinations)} configurations"
    )

    for index, params in enumerate(combinations, start=1):

        model = create_knn_pipeline(
            numeric_features,
            categorical_features,
            params,
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_validation)

        accuracy = accuracy_score(
            y_validation,
            predictions,
        )

        f1 = f1_score(
            y_validation,
            predictions,
            zero_division=0,
        )

        if (
            accuracy > best_accuracy
            or (
                accuracy == best_accuracy
                and f1 > best_f1
            )
        ):

            best_accuracy = accuracy
            best_f1 = f1
            best_params = params.copy()
            best_model = model

    print("\nBest KNN parameters:")
    print(best_params)
    print(f"Best validation accuracy: {best_accuracy:.4f}")

    return best_model, best_params


# ============================================================
# CHRONOLOGICAL OUT-OF-FOLD STACKING
#
# Each meta-training prediction is generated by models
# trained only on earlier rows.
#
# This avoids using future training labels to generate
# predictions for earlier matches.
# ============================================================

def generate_oof_predictions(
    X,
    y,
    dt_model,
    knn_model,
    n_splits=5,
):

    splitter = TimeSeriesSplit(
        n_splits=n_splits
    )

    oof_positions = []

    dt_probabilities = []
    knn_probabilities = []

    for fold, (train_idx, valid_idx) in enumerate(
        splitter.split(X),
        start=1,
    ):

        print(f"Stacking OOF fold {fold}/{n_splits}")

        dt_fold = clone(dt_model)
        knn_fold = clone(knn_model)

        X_fold_train = X.iloc[train_idx]
        y_fold_train = y.iloc[train_idx]

        X_fold_valid = X.iloc[valid_idx]

        dt_fold.fit(
            X_fold_train,
            y_fold_train,
        )

        knn_fold.fit(
            X_fold_train,
            y_fold_train,
        )

        dt_prob = dt_fold.predict_proba(
            X_fold_valid
        )[:, 1]

        knn_prob = knn_fold.predict_proba(
            X_fold_valid
        )[:, 1]

        oof_positions.extend(valid_idx.tolist())

        dt_probabilities.extend(dt_prob.tolist())
        knn_probabilities.extend(knn_prob.tolist())

    meta_X = np.column_stack([
        dt_probabilities,
        knn_probabilities,
    ])

    meta_y = y.iloc[oof_positions].reset_index(drop=True)

    return meta_X, meta_y


def fit_stacking_model(
    X,
    y,
    dt_model,
    knn_model,
):

    print("\nGenerating chronological OOF predictions...")

    meta_X, meta_y = generate_oof_predictions(
        X,
        y,
        dt_model,
        knn_model,
    )

    meta_model = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
    )

    meta_model.fit(
        meta_X,
        meta_y,
    )

    # Refit base learners using all available training data.

    final_dt = clone(dt_model)
    final_knn = clone(knn_model)

    final_dt.fit(X, y)
    final_knn.fit(X, y)

    return {
        "decision_tree": final_dt,
        "knn": final_knn,
        "meta_model": meta_model,
    }


def stacking_predict(stack, X):

    dt_prob = stack["decision_tree"].predict_proba(
        X
    )[:, 1]

    knn_prob = stack["knn"].predict_proba(
        X
    )[:, 1]

    meta_X = np.column_stack([
        dt_prob,
        knn_prob,
    ])

    probabilities = stack["meta_model"].predict_proba(
        meta_X
    )[:, 1]

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    return predictions, probabilities


# ============================================================
# MODEL EVALUATION AND SAVING
# ============================================================

def evaluate_model(
    stage,
    name,
    model,
    X,
    y,
    result_rows,
):

    probabilities = model.predict_proba(X)[:, 1]

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    metrics = calculate_metrics(
        y,
        predictions,
        probabilities,
    )

    print_metrics(name, metrics)

    result_rows.append({
        "stage": stage,
        "model": name,
        **metrics,
    })

    return predictions, probabilities, metrics


def evaluate_stack(
    stage,
    stack,
    X,
    y,
    result_rows,
):

    predictions, probabilities = stacking_predict(
        stack,
        X,
    )

    metrics = calculate_metrics(
        y,
        predictions,
        probabilities,
    )

    print_metrics("DT + KNN STACKING", metrics)

    result_rows.append({
        "stage": stage,
        "model": "DT_KNN_Stacking",
        **metrics,
    })

    return predictions, probabilities, metrics


def save_confusion_matrix(
    stage,
    model_name,
    y_true,
    predictions,
):

    cm = confusion_matrix(
        y_true,
        predictions,
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[
            "Team 2 wins",
            "Team 1 wins",
        ],
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False,
    )

    ax.set_title(
        f"{stage} - {model_name}"
    )

    fig.tight_layout()

    filename = (
        f"{stage.lower()}_"
        f"{model_name.lower().replace(' ', '_')}_cm.png"
    )

    fig.savefig(
        RESULT_DIR / filename,
        dpi=150,
    )

    plt.close(fig)


# ============================================================
# RUN ONE PREDICTION STAGE
# ============================================================

def run_stage(
    stage,
    train,
    validation,
    test,
    numeric_features,
    categorical_features,
    result_rows,
    metadata,
):

    print("\n")
    print("=" * 75)
    print(f"{stage.upper()} PREDICTION EXPERIMENT")
    print("=" * 75)

    feature_columns = (
        numeric_features
        + categorical_features
    )

    X_train = train[feature_columns].copy()
    y_train = train[TARGET].astype(int)

    X_validation = validation[feature_columns].copy()
    y_validation = validation[TARGET].astype(int)

    X_test = test[feature_columns].copy()
    y_test = test[TARGET].astype(int)

    # -----------------------------------------------
    # 1. Tune individual models on validation data
    # -----------------------------------------------

    best_dt, dt_params = tune_decision_tree(
        X_train,
        y_train,
        X_validation,
        y_validation,
        numeric_features,
        categorical_features,
    )

    best_knn, knn_params = tune_knn(
        X_train,
        y_train,
        X_validation,
        y_validation,
        numeric_features,
        categorical_features,
    )

    # -----------------------------------------------
    # 2. Validation evaluation
    # -----------------------------------------------

    print("\nVALIDATION RESULTS")

    dt_val_pred, dt_val_prob, dt_val_metrics = evaluate_model(
        stage,
        "Decision Tree",
        best_dt,
        X_validation,
        y_validation,
        result_rows,
    )

    knn_val_pred, knn_val_prob, knn_val_metrics = evaluate_model(
        stage,
        "KNN",
        best_knn,
        X_validation,
        y_validation,
        result_rows,
    )

    # -----------------------------------------------
    # 3. Fit stacking using training data only
    # -----------------------------------------------

    print("\nTRAINING STACKING HYBRID")

    validation_stack = fit_stacking_model(
        X_train,
        y_train,
        best_dt,
        best_knn,
    )

    _, _, stack_val_metrics = evaluate_stack(
        stage,
        validation_stack,
        X_validation,
        y_validation,
        result_rows,
    )

    # -----------------------------------------------
    # 4. Final training on train + validation
    # -----------------------------------------------

    print("\nREFITTING FINAL MODELS ON TRAIN + VALIDATION")

    train_validation = pd.concat(
        [train, validation],
        ignore_index=True,
    )

    X_train_validation = train_validation[
        feature_columns
    ].copy()

    y_train_validation = (
        train_validation[TARGET].astype(int)
    )

    final_dt = clone(best_dt)

    final_knn = clone(best_knn)

    final_dt.fit(
        X_train_validation,
        y_train_validation,
    )

    final_knn.fit(
        X_train_validation,
        y_train_validation,
    )

    final_stack = fit_stacking_model(
        X_train_validation,
        y_train_validation,
        best_dt,
        best_knn,
    )

    # -----------------------------------------------
    # 5. Untouched final test evaluation
    # -----------------------------------------------

    print("\nFINAL TEST RESULTS")

    dt_test_pred, _, dt_test_metrics = evaluate_model(
        stage,
        "Decision Tree",
        final_dt,
        X_test,
        y_test,
        result_rows,
    )

    knn_test_pred, _, knn_test_metrics = evaluate_model(
        stage,
        "KNN",
        final_knn,
        X_test,
        y_test,
        result_rows,
    )

    stack_test_pred, _, stack_test_metrics = evaluate_stack(
        stage,
        final_stack,
        X_test,
        y_test,
        result_rows,
    )

    # -----------------------------------------------
    # 6. Save confusion matrices
    # -----------------------------------------------

    save_confusion_matrix(
        stage,
        "Decision Tree",
        y_test,
        dt_test_pred,
    )

    save_confusion_matrix(
        stage,
        "KNN",
        y_test,
        knn_test_pred,
    )

    save_confusion_matrix(
        stage,
        "Stacking",
        y_test,
        stack_test_pred,
    )

    # -----------------------------------------------
    # 7. Save final artifacts
    # -----------------------------------------------

    prefix = stage.lower()

    joblib.dump(
        final_dt,
        MODEL_DIR / f"{prefix}_decision_tree.joblib",
    )

    joblib.dump(
        final_knn,
        MODEL_DIR / f"{prefix}_knn.joblib",
    )

    hybrid_artifact = {
        **final_stack,
        "feature_columns": feature_columns,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "threshold": 0.5,
        "target": TARGET,
    }

    joblib.dump(
        hybrid_artifact,
        MODEL_DIR / f"{prefix}_dt_knn_stacking.joblib",
    )

    metadata[stage] = {
        "feature_columns": feature_columns,
        "decision_tree_parameters": dt_params,
        "knn_parameters": knn_params,
        "validation_accuracy": {
            "decision_tree": dt_val_metrics["accuracy"],
            "knn": knn_val_metrics["accuracy"],
            "stacking": stack_val_metrics["accuracy"],
        },
        "test_accuracy": {
            "decision_tree": dt_test_metrics["accuracy"],
            "knn": knn_test_metrics["accuracy"],
            "stacking": stack_test_metrics["accuracy"],
        },
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("IPL TWO-STAGE DT + KNN MODEL TRAINING")
    print("=" * 75)

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )

    data = pd.read_csv(DATA_FILE)

    required = (
        NUMERIC_FEATURES
        + CATEGORICAL_FEATURES
        + POST_TOSS_NUMERIC
        + POST_TOSS_CATEGORICAL
        + ["match_date", "match_id", TARGET]
    )

    missing = [
        column for column in required
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Required columns missing: {missing}"
        )

    train, validation, test = chronological_split(
        data
    )

    result_rows = []
    metadata = {}

    # -----------------------------------------------
    # PRE-TOSS EXPERIMENT
    # -----------------------------------------------

    run_stage(
        "PRE_TOSS",
        train,
        validation,
        test,
        NUMERIC_FEATURES,
        CATEGORICAL_FEATURES,
        result_rows,
        metadata,
    )

    # -----------------------------------------------
    # POST-TOSS EXPERIMENT
    # -----------------------------------------------

    post_numeric = (
        NUMERIC_FEATURES
        + POST_TOSS_NUMERIC
    )

    post_categorical = (
        CATEGORICAL_FEATURES
        + POST_TOSS_CATEGORICAL
    )

    run_stage(
        "POST_TOSS",
        train,
        validation,
        test,
        post_numeric,
        post_categorical,
        result_rows,
        metadata,
    )

    # -----------------------------------------------
    # SAVE METRICS
    # -----------------------------------------------

    metrics_df = pd.DataFrame(result_rows)

    metrics_df.to_csv(
        RESULT_DIR / "two_stage_metrics.csv",
        index=False,
    )

    with open(
        RESULT_DIR / "two_stage_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
        )

    # -----------------------------------------------
    # FINAL COMPARISON
    # -----------------------------------------------

    print("\n")
    print("=" * 75)
    print("FINAL PRE-TOSS VS POST-TOSS COMPARISON")
    print("=" * 75)

    comparison = metrics_df[
        metrics_df["model"] == "DT_KNN_Stacking"
    ][
        ["stage", "model", "accuracy", "precision",
         "recall", "f1", "roc_auc"]
    ]

    print(
        comparison.to_string(
            index=False
        )
    )

    best = metrics_df.loc[
        metrics_df["accuracy"].idxmax()
    ]

    print("\nBEST FINAL TEST RESULT")
    print("-" * 50)

    print("Stage:", best["stage"])
    print("Model:", best["model"])
    print(f"Accuracy: {best['accuracy']:.4f}")
    print(f"Precision: {best['precision']:.4f}")
    print(f"Recall: {best['recall']:.4f}")
    print(f"F1: {best['f1']:.4f}")
    print(f"ROC-AUC: {best['roc_auc']:.4f}")

    print("\nSaved metrics:")
    print(RESULT_DIR / "two_stage_metrics.csv")

    print("\nSaved models:")
    print(MODEL_DIR)

    print("\nEXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
