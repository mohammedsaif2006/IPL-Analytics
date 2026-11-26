
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_selection import mutual_info_classif, f_classif


# ---------------------------------------------------------
# PATHS AND CONFIGURATION
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT / "data" / "processed"
    / "match_features_engineered.csv"
)

OUTPUT_FILE = (
    ROOT / "results"
    / "training_feature_importance.csv"
)

REPORT_FILE = (
    ROOT / "results"
    / "training_feature_importance_report.txt"
)

CHART_FILE = (
    ROOT / "results"
    / "training_feature_importance.png"
)

# Preserve the training period from the previous experiment.
TRAIN_END_DATE = "2019-04-19"


# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------

def main():

    print("=" * 65)
    print("IPL TRAINING-ONLY FEATURE IMPORTANCE")
    print("=" * 65)

    df = pd.read_csv(INPUT_FILE)

    df["match_date"] = pd.to_datetime(df["match_date"])

    df = df.sort_values(
        ["match_date", "match_id"]
    ).reset_index(drop=True)

    # Use training period only.
    train = df[
        df["match_date"] <= TRAIN_END_DATE
    ].copy()

    print("\nTOTAL MATCHES:", len(df))
    print("TRAINING MATCHES:", len(train))
    print("TRAINING END DATE:", train["match_date"].max().date())

    if len(train) != 728:
        raise ValueError(
            f"Expected 728 training matches, found {len(train)}. "
            "Check the chronological split before continuing."
        )

    # -----------------------------------------------------
    # SELECT PRE-TOSS NUMERICAL FEATURES
    # -----------------------------------------------------

    excluded_columns = {
        "match_id",
        "match_date",
        "season",
        "team1_won",
        "winner",
        "toss_winner_is_team1",
    }

    # Exclude names, IDs, dates, target and toss information.
    numeric_features = [
        col
        for col in train.select_dtypes(include=np.number).columns
        if col not in excluded_columns
    ]

    if not numeric_features:
        raise ValueError("No numerical features found.")

    X = train[numeric_features].copy()
    y = train["team1_won"].astype(int)

    # Replace any unexpected infinite values.
    X = X.replace([np.inf, -np.inf], np.nan)

    # Training-only median imputation.
    medians = X.median()
    X = X.fillna(medians).fillna(0)

    print("\nNUMERICAL FEATURES:", len(numeric_features))

    # -----------------------------------------------------
    # MUTUAL INFORMATION
    # -----------------------------------------------------

    mi_scores = mutual_info_classif(
        X,
        y,
        discrete_features=False,
        random_state=42
    )

    # -----------------------------------------------------
    # ANOVA F-SCORE
    # -----------------------------------------------------

    f_scores, p_values = f_classif(X, y)

    # Handle undefined values for constant features.
    f_scores = np.nan_to_num(
        f_scores,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    p_values = np.nan_to_num(
        p_values,
        nan=1.0,
        posinf=1.0,
        neginf=1.0
    )

    # -----------------------------------------------------
    # RANK FEATURES
    # -----------------------------------------------------

    results = pd.DataFrame({
        "feature": numeric_features,
        "mutual_information": mi_scores,
        "anova_f_score": f_scores,
        "anova_p_value": p_values,
    })

    results["mi_rank"] = (
        results["mutual_information"]
        .rank(ascending=False, method="min")
        .astype(int)
    )

    results["anova_rank"] = (
        results["anova_f_score"]
        .rank(ascending=False, method="min")
        .astype(int)
    )

    results["average_rank"] = (
        results["mi_rank"] + results["anova_rank"]
    ) / 2

    results = results.sort_values(
        ["average_rank", "mutual_information"],
        ascending=[True, False]
    ).reset_index(drop=True)

    # -----------------------------------------------------
    # SAVE RESULTS
    # -----------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # -----------------------------------------------------
    # REPORT
    # -----------------------------------------------------

    report = [
        "IPL TRAINING-ONLY FEATURE IMPORTANCE REPORT",
        "=" * 65,
        "",
        f"Total dataset matches: {len(df)}",
        f"Training matches: {len(train)}",
        f"Training period ends: {TRAIN_END_DATE}",
        f"Numerical features evaluated: {len(numeric_features)}",
        "",
        "METHODS",
        "-" * 65,
        "1. Mutual Information",
        "2. ANOVA F-score",
        "",
        "TOP 15 FEATURES",
        "-" * 65,
        results.head(15).round(5).to_string(index=False),
        "",
        "IMPORTANT NOTES",
        "-" * 65,
        "Only training-period rows were used.",
        "No validation or test labels were used.",
        "Toss information was excluded for pre-toss analysis.",
        "Statistical rankings do not guarantee predictive improvement.",
        "Feature selection must be confirmed using validation data.",
    ]

    REPORT_FILE.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    # -----------------------------------------------------
    # PLOT TOP 15 FEATURES
    # -----------------------------------------------------

    top = results.head(15).sort_values(
        "mutual_information",
        ascending=True
    )

    plt.figure(figsize=(11, 7))

    plt.barh(
        top["feature"],
        top["mutual_information"]
    )

    plt.xlabel("Mutual Information Score")
    plt.ylabel("Feature")
    plt.title("IPL Feature Importance - Training Data Only")
    plt.tight_layout()

    plt.savefig(
        CHART_FILE,
        dpi=300
    )

    plt.close()

    # -----------------------------------------------------
    # DISPLAY
    # -----------------------------------------------------

    print("\nTOP 15 FEATURES:")
    print(
        results.head(15).round(5).to_string(index=False)
    )

    print("\nOUTPUT FILES:")
    print(OUTPUT_FILE)
    print(REPORT_FILE)
    print(CHART_FILE)

    print("\nFEATURE IMPORTANCE ANALYSIS COMPLETED.")


if __name__ == "__main__":
    main()
