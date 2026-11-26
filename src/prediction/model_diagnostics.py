"""Phase 11: Model diagnostics for the selected IPL Decision Tree.

Validation metrics are on the configuration-selection set.
Test metrics are retrospective because the test set was used in prior
experiments. This script does not tune or select using test results.
"""

from pathlib import Path
import json
import warnings

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data" / "processed" / "match_features_engineered.csv"
CONFIG_FILE = (
    ROOT / "results" / "engineered_feature_experiment"
    / "selected_configurations.json"
)
OUTPUT_DIR = ROOT / "results" / "model_diagnostics"

TRAIN_END = pd.Timestamp("2019-04-19")
VALIDATION_END = pd.Timestamp("2022-04-08")
TARGET = "team1_won"
CONFIG_KEY = "all_features_decision_tree"

EXPECTED_SPLIT = (728, 160, 202)
EXPECTED_PARAMETERS = {
    "max_depth": 4,
    "min_samples_leaf": 10,
    "min_samples_split": 10,
    "class_weight": "balanced",
}

EXCLUDED_NUMERIC = {
    "match_id",
    TARGET,
    "toss_winner_is_team1",
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def get_metrics(model, x, y):
    pred = model.predict(x)
    prob = model.predict_proba(x)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, prob)),
        "brier_score": float(brier_score_loss(y, prob)),
        "log_loss": float(log_loss(y, prob, labels=[0, 1])),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "predicted_team1_wins": int(pred.sum()),
        "observed_team1_wins": int(y.sum()),
        "mean_predicted_probability": float(prob.mean()),
        "observed_win_rate": float(y.mean()),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with CONFIG_FILE.open(encoding="utf-8") as f:
        configurations = json.load(f)

    check(CONFIG_KEY in configurations, f"Missing config: {CONFIG_KEY}")
    selected = configurations[CONFIG_KEY]
    features = selected["features"]
    parameters = selected["parameters"]

    check(len(features) == 33, f"Expected 33 features, found {len(features)}")
    check(
        parameters == EXPECTED_PARAMETERS,
        f"Configuration mismatch: {parameters}",
    )

    df = pd.read_csv(DATA_FILE)
    check("match_date" in df.columns, "Dataset is missing match_date")
    check(TARGET in df.columns, f"Dataset is missing {TARGET}")

    df["match_date"] = pd.to_datetime(df["match_date"], errors="raise")
    df = df.sort_values(["match_date", "match_id"]).reset_index(drop=True)

    missing = [column for column in features if column not in df.columns]
    check(not missing, f"Selected features missing from dataset: {missing}")

    train = df[df["match_date"] <= TRAIN_END].copy()
    validation = df[
        (df["match_date"] > TRAIN_END)
        & (df["match_date"] <= VALIDATION_END)
    ].copy()
    test = df[df["match_date"] > VALIDATION_END].copy()

    split = (len(train), len(validation), len(test))
    check(split == EXPECTED_SPLIT, f"Unexpected split sizes: {split}")

    x_train = train[features]
    y_train = train[TARGET].astype(int)
    x_validation = validation[features]
    y_validation = validation[TARGET].astype(int)
    x_test = test[features]
    y_test = test[TARGET].astype(int)

    # The imputer is retained for consistency and safe handling of missing
    # numeric values; the checked source experiment reported no missing data.
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("tree", DecisionTreeClassifier(**parameters, random_state=42)),
    ])
    model.fit(x_train, y_train)

    split_metrics = {
        "training_fit": get_metrics(model, x_train, y_train),
        "validation_configuration_selection_set": get_metrics(
            model, x_validation, y_validation
        ),
        "test_retrospective_only": get_metrics(model, x_test, y_test),
    }

    all_predictions = []
    for split_name, part, x, y in [
        ("training_fit", train, x_train, y_train),
        ("validation_configuration_selection_set", validation, x_validation, y_validation),
        ("test_retrospective_only", test, x_test, y_test),
    ]:
        pred = model.predict(x)
        prob = model.predict_proba(x)[:, 1]
        rows = pd.DataFrame({
            "split": split_name,
            "match_id": part["match_id"].to_numpy(),
            "match_date": part["match_date"].dt.strftime("%Y-%m-%d").to_numpy(),
            "actual_team1_won": y.to_numpy(),
            "predicted_team1_won": pred,
            "predicted_team1_win_probability": prob,
        })
        all_predictions.append(rows)

    pd.concat(all_predictions, ignore_index=True).to_csv(
        OUTPUT_DIR / "predictions_by_match.csv", index=False
    )

    metrics_payload = {
        "diagnostic_notice": (
            "Test results are retrospective only. The test set has been used "
            "in prior experiments. No tuning or selection was performed from "
            "test results in this script."
        ),
        "validation_notice": (
            "Validation was used for configuration selection in the prior "
            "experiment; validation metrics here are not an untouched estimate."
        ),
        "model": "DecisionTreeClassifier",
        "configuration_source": str(CONFIG_FILE.relative_to(ROOT)),
        "feature_count": len(features),
        "features": features,
        "parameters": parameters,
        "split_boundaries": {
            "train_through": str(TRAIN_END.date()),
            "validation_after_train_through": str(VALIDATION_END.date()),
            "test_after": str(VALIDATION_END.date()),
        },
        "split_sizes": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        },
        "metrics": split_metrics,
    }
    (OUTPUT_DIR / "diagnostics_summary.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )

    metric_rows = []
    for split_name, values in split_metrics.items():
        metric_rows.append({"split": split_name, **values})
    pd.DataFrame(metric_rows).to_csv(
        OUTPUT_DIR / "split_metrics.csv", index=False
    )

    tree = model.named_steps["tree"]
    importances = pd.DataFrame({
        "feature": features,
        "importance": tree.feature_importances_,
    }).sort_values("importance", ascending=False)
    importances.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)

    # Tree diagram
    plt.figure(figsize=(24, 13))
    plot_tree(
        tree,
        feature_names=features,
        class_names=["Team 2 won", "Team 1 won"],
        filled=True,
        rounded=True,
        impurity=True,
        proportion=False,
        fontsize=8,
    )
    plt.title(
        "Decision Tree — trained on 728 training matches\n"
        "Configuration selected in prior validation experiment"
    )
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "decision_tree.png", dpi=180, bbox_inches="tight")
    plt.close()

    # Confusion matrices. Test plot title explicitly marks retrospective status.
    plot_splits = [
        ("validation_configuration_selection_set", validation, x_validation, y_validation),
        ("test_retrospective_only", test, x_test, y_test),
    ]
    for split_name, part, x, y in plot_splits:
        cm = confusion_matrix(y, model.predict(x), labels=[0, 1])
        fig, ax = plt.subplots(figsize=(6, 5))
        image = ax.imshow(cm, cmap="Blues")
        ax.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=["Team 2 won", "Team 1 won"],
            yticklabels=["Team 2 won", "Team 1 won"],
            xlabel="Predicted",
            ylabel="Actual",
        )
        for (row, col), value in np.ndenumerate(cm):
            ax.text(col, row, str(value), ha="center", va="center")
        title = split_name.replace("_", " ").title()
        ax.set_title(f"{title} confusion matrix")
        fig.colorbar(image, ax=ax)
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"confusion_matrix_{split_name}.png", dpi=160)
        plt.close(fig)

    # ROC and precision-recall curves: separate files to keep test labeling clear.
    for split_name, x, y in [
        ("validation_configuration_selection_set", x_validation, y_validation),
        ("test_retrospective_only", x_test, y_test),
    ]:
        prob = model.predict_proba(x)[:, 1]
        fig, ax = plt.subplots(figsize=(7, 6))
        RocCurveDisplay.from_predictions(y, prob, ax=ax)
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
        ax.set_title(f"{split_name.replace('_', ' ').title()} ROC")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"roc_{split_name}.png", dpi=160)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 6))
        PrecisionRecallDisplay.from_predictions(y, prob, ax=ax)
        ax.set_title(f"{split_name.replace('_', ' ').title()} precision-recall")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"precision_recall_{split_name}.png", dpi=160)
        plt.close(fig)

    # Detailed classification reports
    report_lines = [
        "IPL ANALYTICS — PHASE 11 MODEL DIAGNOSTICS",
        "=" * 72,
        "Model: selected full-feature Decision Tree",
        f"Numeric features: {len(features)}",
        f"Parameters: {parameters}",
        f"Chronological split (train/validation/test): {split}",
        "",
        "Validation metrics use the configuration-selection set.",
        "Test-based metrics and charts are RETROSPECTIVE ONLY.",
        "The test set was used in prior experiments; no test-based tuning or",
        "selection was performed by this diagnostics script.",
        "",
        "METRICS",
        "-" * 72,
    ]
    for split_name, values in split_metrics.items():
        report_lines.extend([
            "",
            split_name.upper(),
            json.dumps(values, indent=2),
        ])
        part = {
            "training_fit": (x_train, y_train),
            "validation_configuration_selection_set": (x_validation, y_validation),
            "test_retrospective_only": (x_test, y_test),
        }[split_name]
        x, y = part
        report_lines.extend([
            "",
            "Classification report:",
            classification_report(
                y, model.predict(x),
                labels=[0, 1],
                target_names=["Team 2 won (0)", "Team 1 won (1)"],
                zero_division=0,
            ),
        ])

    report_lines.extend([
        "",
        "TREE STRUCTURE",
        "-" * 72,
        f"Actual depth: {tree.get_depth()}",
        f"Leaf count: {tree.get_n_leaves()}",
        f"Training samples at root: {int(tree.tree_.n_node_samples[0])}",
        "",
        "TOP FEATURE IMPORTANCES",
        "-" * 72,
        importances.head(15).to_string(index=False),
    ])
    (OUTPUT_DIR / "diagnostics_report.txt").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )

    print("Phase 11 diagnostics completed.")
    print(f"Split sizes (train/validation/test): {split}")
    print(f"Tree depth: {tree.get_depth()}; leaves: {tree.get_n_leaves()}")
    print("\nSplit metrics:")
    print(pd.DataFrame(metric_rows).round(4).to_string(index=False))
    print(f"\nOutput folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()