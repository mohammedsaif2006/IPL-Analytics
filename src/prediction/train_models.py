
"""
IPL Match Win Probability & Team Selection
Phase 5: Decision Tree, KNN and Hybrid Model

Models:
1. Decision Tree
2. K-Nearest Neighbors
3. Hybrid Soft Voting Classifier

Uses chronological train/test splitting to reduce
future-data leakage.
"""

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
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

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("\nLoading IPL match dataset...")

if not DATA_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_FILE}"
    )

df = pd.read_csv(DATA_FILE)

print("Dataset shape:", df.shape)

TARGET = "team1_won"

if TARGET not in df.columns:
    raise ValueError(f"Missing target column: {TARGET}")

# --------------------------------------------------
# 3. CHRONOLOGICAL ORDER AND TARGET
# --------------------------------------------------

if "match_date" not in df.columns:
    raise ValueError("match_date column is required.")

df["match_date"] = pd.to_datetime(
    df["match_date"],
    errors="coerce"
)

df = df.dropna(
    subset=["match_date", TARGET]
).copy()

df[TARGET] = pd.to_numeric(
    df[TARGET],
    errors="coerce"
)

df = df.dropna(subset=[TARGET])

df[TARGET] = df[TARGET].astype(int)

df = df.sort_values(
    ["match_date", "match_id"]
).reset_index(drop=True)

# --------------------------------------------------
# 4. SELECT PRE-MATCH FEATURES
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
    col for col in numeric_features
    if col in df.columns
]

categorical_features = [
    col for col in categorical_features
    if col in df.columns
]

feature_columns = (
    numeric_features + categorical_features
)

if not feature_columns:
    raise ValueError("No valid predictor features found.")

X = df[feature_columns].copy()
y = df[TARGET].copy()

print("\nSelected features:", len(feature_columns))
print("Numeric features:", len(numeric_features))
print("Categorical features:", len(categorical_features))

# --------------------------------------------------
# 5. CHRONOLOGICAL TRAIN/TEST SPLIT
# --------------------------------------------------

# Reserve the latest 20% of match records for testing.
split_index = int(len(df) * 0.80)

# Avoid splitting matches from the same date across
# train and test sets.
split_date = df.loc[split_index, "match_date"]

train_mask = df["match_date"] < split_date
test_mask = df["match_date"] >= split_date

X_train = X.loc[train_mask].copy()
X_test = X.loc[test_mask].copy()

y_train = y.loc[train_mask].copy()
y_test = y.loc[test_mask].copy()

if X_train.empty or X_test.empty:
    raise ValueError("Chronological split produced an empty dataset.")

if y_train.nunique() < 2 or y_test.nunique() < 2:
    raise ValueError(
        "Both training and testing sets must contain both outcome classes."
    )

print("\nChronological split:")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Training ends before:", split_date.date())
print("Testing starts on:", X_test.index.min())

# --------------------------------------------------
# 6. PREPROCESSING
# --------------------------------------------------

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
        "encoder",
        OneHotEncoder(
            handle_unknown="ignore"
        )
    ),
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

preprocessor = ColumnTransformer(
    transformers=transformers
)

# --------------------------------------------------
# 7. DEFINE MODELS
# --------------------------------------------------

decision_tree = Pipeline([
    ("preprocessing", preprocessor),
    (
        "classifier",
        DecisionTreeClassifier(
            max_depth=6,
            min_samples_split=20,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=42
        )
    )
])

knn = Pipeline([
    ("preprocessing", preprocessor),
    (
        "classifier",
        KNeighborsClassifier(
            n_neighbors=15,
            weights="distance",
            metric="minkowski",
            p=2
        )
    )
])

hybrid = VotingClassifier(
    estimators=[
        ("decision_tree", decision_tree),
        ("knn", knn)
    ],
    voting="soft",
    weights=[1, 1]
)

models = {
    "Decision Tree": decision_tree,
    "KNN": knn,
    "Hybrid DT + KNN": hybrid,
}

# --------------------------------------------------
# 8. TRAIN AND EVALUATE
# --------------------------------------------------

results = []
trained_models = {}

print("\nStarting model training...")

for name, model in models.items():

    print("\n" + "=" * 55)
    print("Training:", name)
    print("=" * 55)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(
        y_test, predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test,
        probabilities
    )

    results.append({
        "model": name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc,
    })

    trained_models[name] = model

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[
            "Team 2 Won",
            "Team 1 Won"
        ]
    )

    display.plot(
        values_format="d"
    )

    plt.title(f"{name} - Confusion Matrix")
    plt.tight_layout()

    safe_name = name.lower().replace(" ", "_").replace("+", "plus")

    plt.savefig(
        RESULTS_DIR / f"{safe_name}_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

# --------------------------------------------------
# 9. SAVE METRICS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="roc_auc",
    ascending=False
).reset_index(drop=True)

metrics_file = RESULTS_DIR / "model_comparison.csv"

results_df.to_csv(
    metrics_file,
    index=False
)

print("\nMODEL COMPARISON")
print("=" * 70)
print(results_df.to_string(index=False))

# --------------------------------------------------
# 10. SAVE TRAINED MODELS
# --------------------------------------------------

for name, model in trained_models.items():

    safe_name = name.lower().replace(" ", "_").replace("+", "plus")

    model_path = MODEL_DIR / f"{safe_name}.joblib"

    joblib.dump(
        model,
        model_path
    )

    print(f"Saved model: {model_path}")

# --------------------------------------------------
# 11. SAVE MODEL METADATA
# --------------------------------------------------

metadata = {
    "target": TARGET,
    "features": feature_columns,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "train_records": int(len(X_train)),
    "test_records": int(len(X_test)),
    "train_last_date": str(X_train.index.max()),
    "test_start_date": str(split_date.date()),
    "models": list(models.keys()),
    "best_model_by_roc_auc": str(
        results_df.iloc[0]["model"]
    ),
}

metadata_file = MODEL_DIR / "model_metadata.json"

with open(
    metadata_file,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metadata,
        file,
        indent=4
    )

# --------------------------------------------------
# 12. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 65)
print("IPL PREDICTION MODEL TRAINING COMPLETED")
print("=" * 65)

print("\nBest model by ROC-AUC:")
print(results_df.iloc[0]["model"])

print("\nGenerated files:")
print("1. models/decision_tree.joblib")
print("2. models/knn.joblib")
print("3. models/hybrid_dt_plus_knn.joblib")
print("4. models/model_metadata.json")
print("5. results/model_comparison.csv")
print("6. Results confusion matrix PNG files")

print("\nPhase 5 training completed successfully!")
