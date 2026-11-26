
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "processed" / "match_features_with_elo.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "match_features_engineered.csv"
REPORT_FILE = ROOT / "results" / "feature_engineering_report.txt"


# ---------------------------------------------------------
# REQUIRED INPUT COLUMNS
# ---------------------------------------------------------

REQUIRED_COLUMNS = [
    "match_id",
    "match_date",
    "team1",
    "team2",
    "team1_won",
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
]


# ---------------------------------------------------------
# MAIN FEATURE ENGINEERING
# ---------------------------------------------------------

def main():

    print("=" * 65)
    print("IPL ADVANCED FEATURE ENGINEERING")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    print(f"\nOriginal dataset shape: {df.shape}")

    # Check required columns
    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Parse and validate dates
    df["match_date"] = pd.to_datetime(
        df["match_date"],
        errors="coerce"
    )

    if df["match_date"].isna().any():
        raise ValueError("Invalid or missing match dates found.")

    # Sort chronologically
    df = df.sort_values(
        ["match_date", "match_id"]
    ).reset_index(drop=True)

    # Check duplicate match IDs
    if df["match_id"].duplicated().any():
        raise ValueError("Duplicate match IDs found.")

    # Validate target
    if not df["team1_won"].isin([0, 1]).all():
        raise ValueError("Target must contain only 0 and 1.")

    # -----------------------------------------------------
    # 1. HISTORICAL TEAM STRENGTH
    # -----------------------------------------------------

    df["historical_win_rate_difference"] = (
        df["team1_win_rate"] - df["team2_win_rate"]
    )

    df["historical_wins_difference"] = (
        df["team1_wins_before"] - df["team2_wins_before"]
    )

    df["matches_played_difference"] = (
        df["team1_matches_before"] - df["team2_matches_before"]
    )

    # -----------------------------------------------------
    # 2. RECENT FORM
    # -----------------------------------------------------

    df["recent_form_difference"] = (
        df["team1_recent_win_rate"]
        - df["team2_recent_win_rate"]
    )

    df["recent_wins_difference"] = (
        df["team1_recent_wins"] - df["team2_recent_wins"]
    )

    # -----------------------------------------------------
    # 3. HEAD-TO-HEAD STRENGTH
    # -----------------------------------------------------

    df["h2h_win_rate_difference"] = (
        df["team1_h2h_win_rate"]
        - df["team2_h2h_win_rate"]
    )

    df["h2h_wins_difference"] = (
        df["team1_h2h_wins"] - df["team2_h2h_wins"]
    )

    # -----------------------------------------------------
    # 4. VENUE PERFORMANCE
    # -----------------------------------------------------

    df["venue_win_rate_difference"] = (
        df["team1_venue_win_rate"]
        - df["team2_venue_win_rate"]
    )

    df["venue_experience_difference"] = (
        df["team1_venue_matches"]
        - df["team2_venue_matches"]
    )

    # -----------------------------------------------------
    # 5. ELO FEATURES
    # -----------------------------------------------------

    # Recalculate as a consistency check
    calculated_elo_difference = (
        df["team1_elo_before"] - df["team2_elo_before"]
    )

    elo_error = (
        calculated_elo_difference - df["elo_difference"]
    ).abs().max()

    if elo_error > 0.000001:
        raise ValueError(
            f"Elo difference inconsistency detected: {elo_error}"
        )

    df["average_team_elo"] = (
        df["team1_elo_before"] + df["team2_elo_before"]
    ) / 2

    # -----------------------------------------------------
    # 6. FEATURE VALIDATION
    # -----------------------------------------------------

    engineered_features = [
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

    # Ensure all new features are numeric and finite
    for col in engineered_features:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    if not np.isfinite(
        df[engineered_features].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Missing or infinite values found in engineered features."
        )

    # -----------------------------------------------------
    # 7. SAVE DATASET
    # -----------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # -----------------------------------------------------
    # 8. GENERATE REPORT
    # -----------------------------------------------------

    report_lines = [
        "IPL ADVANCED FEATURE ENGINEERING REPORT",
        "=" * 60,
        "",
        f"Original dataset: {INPUT_FILE.name}",
        f"Output dataset: {OUTPUT_FILE.name}",
        f"Total matches: {len(df)}",
        f"Total columns: {len(df.columns)}",
        f"New features created: {len(engineered_features)}",
        "",
        "NEW FEATURES",
        "-" * 60,
    ]

    for feature in engineered_features:
        report_lines.append(feature)

    report_lines.extend([
        "",
        "VALIDATION",
        "-" * 60,
        f"Duplicate match IDs: {df['match_id'].duplicated().sum()}",
        f"Missing dates: {df['match_date'].isna().sum()}",
        f"Missing values in new features: "
        f"{df[engineered_features].isna().sum().sum()}",
        f"Maximum Elo difference error: {elo_error:.10f}",
        f"Target values: {sorted(df['team1_won'].unique().tolist())}",
        "",
        "TEMPORAL SAFETY",
        "-" * 60,
        "This script only derives features from existing pre-match fields.",
        "It does not use match outcomes to calculate predictors.",
        "The original date-grouped historical feature calculations are retained.",
        "No new same-day or future match statistics are calculated.",
        "",
        "FEATURE SUMMARY",
        "-" * 60,
        df[engineered_features].describe().round(4).to_string(),
    ])

    REPORT_FILE.write_text(
        "\n".join(report_lines),
        encoding="utf-8"
    )

    # -----------------------------------------------------
    # 9. DISPLAY RESULTS
    # -----------------------------------------------------

    print("\nNEW FEATURES CREATED:")
    for feature in engineered_features:
        print(f"  + {feature}")

    print("\nVALIDATION:")
    print("Duplicate match IDs:", df["match_id"].duplicated().sum())
    print("Missing new feature values:",
          df[engineered_features].isna().sum().sum())
    print(f"Maximum Elo difference error: {elo_error:.10f}")

    print("\nFEATURE SAMPLE:")
    display_columns = [
        "match_date",
        "team1",
        "team2",
        "elo_difference",
        "historical_win_rate_difference",
        "recent_form_difference",
        "h2h_win_rate_difference",
        "venue_win_rate_difference",
        "team1_won",
    ]

    print(
        df[display_columns].head(10).to_string(index=False)
    )

    print("\nOUTPUT FILES:")
    print(OUTPUT_FILE)
    print(REPORT_FILE)

    print("\n" + "=" * 65)
    print("FEATURE ENGINEERING COMPLETED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    main()
