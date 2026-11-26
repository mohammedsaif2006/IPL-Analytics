
from pathlib import Path
from collections import defaultdict

import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "processed" / "match_features_normalized.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "match_features_with_elo.csv"
REPORT_FILE = ROOT / "results" / "elo_features_report.txt"

INITIAL_RATING = 1500.0
K_FACTOR = 32.0


def expected_score(rating_a, rating_b):
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))


def main():

    print("=" * 65)
    print("IPL HISTORICAL ELO FEATURE GENERATION")
    print("=" * 65)

    data = pd.read_csv(INPUT_FILE)

    required = [
        "match_id", "match_date",
        "team1", "team2", "team1_won",
    ]

    missing = [c for c in required if c not in data.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    data["match_date"] = pd.to_datetime(
        data["match_date"],
        errors="raise",
    )

    if data["match_id"].duplicated().any():
        raise ValueError("Duplicate match IDs found.")

    if not data["team1_won"].isin([0, 1]).all():
        raise ValueError("Invalid target values.")

    if (data["team1"] == data["team2"]).any():
        raise ValueError("A match contains the same team twice.")

    data = data.sort_values(
        ["match_date", "match_id"]
    ).reset_index(drop=True)

    teams = sorted(
        set(data["team1"]) | set(data["team2"])
    )

    ratings = {
        team: INITIAL_RATING
        for team in teams
    }

    elo_columns = [
        "team1_elo_before",
        "team2_elo_before",
        "elo_difference",
        "team1_elo_expected_win_probability",
    ]

    for column in elo_columns:
        data[column] = np.nan

    # Group by date so every match on a date uses
    # ratings from before that date's results.

    for match_date, group in data.groupby(
        "match_date",
        sort=True,
    ):

        daily_deltas = defaultdict(float)

        for index, row in group.iterrows():

            team1 = row["team1"]
            team2 = row["team2"]

            rating1 = ratings[team1]
            rating2 = ratings[team2]

            expected1 = expected_score(
                rating1,
                rating2,
            )

            actual1 = int(row["team1_won"])
            actual2 = 1 - actual1

            data.at[index, "team1_elo_before"] = rating1
            data.at[index, "team2_elo_before"] = rating2

            data.at[index, "elo_difference"] = (
                rating1 - rating2
            )

            data.at[
                index,
                "team1_elo_expected_win_probability",
            ] = expected1

            # Aggregate changes instead of overwriting
            # a team's update when it plays multiple
            # matches on the same date.

            daily_deltas[team1] += (
                K_FACTOR * (actual1 - expected1)
            )

            daily_deltas[team2] += (
                K_FACTOR * (actual2 - (1 - expected1))
            )

        # Apply all rating changes after the date is complete.

        for team, delta in daily_deltas.items():
            ratings[team] += delta

    # Validation

    missing_values = int(
        data[elo_columns].isna().sum().sum()
    )

    if missing_values != 0:
        raise ValueError("Missing Elo values detected.")

    probabilities = data[
        "team1_elo_expected_win_probability"
    ]

    if not probabilities.between(0, 1).all():
        raise ValueError("Invalid Elo probabilities.")

    difference_error = (
        data["team1_elo_before"]
        - data["team2_elo_before"]
        - data["elo_difference"]
    ).abs().max()

    if difference_error > 1e-8:
        raise ValueError("Elo difference verification failed.")

    if not data["match_date"].is_monotonic_increasing:
        raise ValueError("Chronological order validation failed.")

    # Save separate output; original data remains unchanged.

    data.to_csv(OUTPUT_FILE, index=False)

    ranked_teams = sorted(
        ratings.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    report = [
        "IPL ELO FEATURE GENERATION REPORT",
        "=" * 50,
        f"Total matches: {len(data)}",
        f"Unique teams: {len(teams)}",
        f"Initial rating: {INITIAL_RATING}",
        f"K factor: {K_FACTOR}",
        "Same-day updates: aggregated before application",
        f"Missing Elo values: {missing_values}",
        f"Maximum difference error: {difference_error}",
        "",
        "FINAL HISTORICAL ELO RATINGS",
    ]

    for team, rating in ranked_teams:
        report.append(f"{team}: {rating:.4f}")

    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_FILE.write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\nELO FEATURE GENERATION COMPLETED")
    print("Matches:", len(data))
    print("Unique teams:", len(teams))
    print("Missing Elo values:", missing_values)
    print("Maximum difference error:", difference_error)

    print("\nTOP 5 FINAL ELO RATINGS")

    for team, rating in ranked_teams[:5]:
        print(f"{team}: {rating:.4f}")

    print("\nSaved dataset:", OUTPUT_FILE)
    print("Saved report:", REPORT_FILE)


if __name__ == "__main__":
    main()
