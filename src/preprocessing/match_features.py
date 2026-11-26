
from pathlib import Path
from collections import defaultdict

import pandas as pd


# ============================================================
# IPL MATCH FEATURE ENGINEERING
# Main objective: Decision Tree + KNN
# Supporting techniques: ANOVA and PCA
# Same-day leakage prevention
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "results"

MATCHES_FILE = DATA_DIR / "matches_clean.csv"

OUTPUT_FILE = DATA_DIR / "match_features.csv"
REPORT_FILE = RESULTS_DIR / "match_features_report.txt"


def safe_rate(wins, total_matches):
    if total_matches == 0:
        return 0.0
    return wins / total_matches


def get_recent_form(results, window=5):
    recent_results = results[-window:]

    if not recent_results:
        return 0, 0.0

    recent_wins = sum(recent_results)
    recent_rate = recent_wins / len(recent_results)

    return recent_wins, recent_rate


def main():

    print("=" * 70)
    print("IPL MATCH FEATURE ENGINEERING")
    print("Same-day leakage prevention enabled")
    print("=" * 70)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load matches

    matches = pd.read_csv(MATCHES_FILE)

    required_columns = [
        "id", "date", "team1", "team2",
        "winner", "venue", "city", "season"
    ]

    for column in required_columns:
        if column not in matches.columns:
            raise ValueError(
                f"Required column missing: {column}"
            )

    print("Loaded match records:", len(matches))

    # 2. Clean data

    matches["date"] = pd.to_datetime(
        matches["date"],
        errors="coerce"
    )

    for column in [
        "team1", "team2", "winner",
        "venue", "city", "season"
    ]:
        matches[column] = (
            matches[column]
            .astype("string")
            .str.strip()
        )

    matches = matches.dropna(
        subset=["date", "team1", "team2"]
    ).copy()

    matches = matches[
        matches["team1"] != matches["team2"]
    ].copy()

    matches = matches.sort_values(
        ["date", "id"],
        kind="stable"
    ).reset_index(drop=True)

    original_valid_matches = len(matches)

    # 3. Historical records

    team_history = defaultdict(list)

    head_to_head = defaultdict(
        lambda: defaultdict(int)
    )

    venue_history = defaultdict(
        lambda: defaultdict(lambda: [0, 0])
    )

    feature_rows = []
    skipped_matches = 0

    # 4. Process matches date by date

    print("\nProcessing matches by date...")

    for match_date, daily_matches in matches.groupby(
        "date", sort=True
    ):

        daily_updates = []

        # Calculate every feature using only
        # history from dates strictly before this date.

        for _, match in daily_matches.iterrows():

            match_id = match["id"]

            team1 = match["team1"]
            team2 = match["team2"]

            winner = match["winner"]

            venue = match["venue"]
            city = match["city"]
            season = match["season"]

            if pd.isna(venue) or not str(venue).strip():
                venue = "Unknown"

            if pd.isna(city) or not str(city).strip():
                city = "Unknown"

            # Only completed matches with valid winners.

            if pd.isna(winner) or winner not in [team1, team2]:
                skipped_matches += 1
                continue

            # Team 1 history

            team1_results = team_history[team1]

            team1_matches = len(team1_results)
            team1_wins = sum(team1_results)

            team1_recent_wins, team1_recent_rate = (
                get_recent_form(team1_results)
            )

            team1_win_rate = safe_rate(
                team1_wins, team1_matches
            )

            # Team 2 history

            team2_results = team_history[team2]

            team2_matches = len(team2_results)
            team2_wins = sum(team2_results)

            team2_recent_wins, team2_recent_rate = (
                get_recent_form(team2_results)
            )

            team2_win_rate = safe_rate(
                team2_wins, team2_matches
            )

            # Head-to-head

            pair_key = tuple(sorted([team1, team2]))

            team1_h2h_wins = head_to_head[pair_key][team1]
            team2_h2h_wins = head_to_head[pair_key][team2]

            h2h_matches = (
                team1_h2h_wins + team2_h2h_wins
            )

            team1_h2h_rate = safe_rate(
                team1_h2h_wins, h2h_matches
            )

            team2_h2h_rate = safe_rate(
                team2_h2h_wins, h2h_matches
            )

            # Venue statistics

            team1_venue_wins, team1_venue_matches = (
                venue_history[venue][team1]
            )

            team2_venue_wins, team2_venue_matches = (
                venue_history[venue][team2]
            )

            team1_venue_rate = safe_rate(
                team1_venue_wins,
                team1_venue_matches
            )

            team2_venue_rate = safe_rate(
                team2_venue_wins,
                team2_venue_matches
            )

            # Construct feature row

            row = {
                "match_id": match_id,
                "match_date": match_date.strftime("%Y-%m-%d"),
                "season": (
                    str(season)
                    if pd.notna(season)
                    else "Unknown"
                ),
                "venue": str(venue),
                "city": str(city),

                "team1": str(team1),
                "team2": str(team2),

                "team1_matches_before": team1_matches,
                "team2_matches_before": team2_matches,

                "team1_wins_before": team1_wins,
                "team2_wins_before": team2_wins,

                "team1_win_rate": team1_win_rate,
                "team2_win_rate": team2_win_rate,

                "team1_recent_wins": team1_recent_wins,
                "team2_recent_wins": team2_recent_wins,

                "team1_recent_win_rate": team1_recent_rate,
                "team2_recent_win_rate": team2_recent_rate,

                "h2h_matches_before": h2h_matches,

                "team1_h2h_wins": team1_h2h_wins,
                "team2_h2h_wins": team2_h2h_wins,

                "team1_h2h_win_rate": team1_h2h_rate,
                "team2_h2h_win_rate": team2_h2h_rate,

                "team1_venue_matches": team1_venue_matches,
                "team2_venue_matches": team2_venue_matches,

                "team1_venue_win_rate": team1_venue_rate,
                "team2_venue_win_rate": team2_venue_rate,

                "winner": str(winner),
                "team1_won": int(winner == team1)
            }

            feature_rows.append(row)

            # Queue result for later history update.
            # Do not update shared history yet.

            daily_updates.append({
                "team1": team1,
                "team2": team2,
                "winner": winner,
                "venue": venue
            })

        # Update history only after all matches
        # for this date have their features calculated.

        for update in daily_updates:

            team1 = update["team1"]
            team2 = update["team2"]
            winner = update["winner"]
            venue = update["venue"]

            team_history[team1].append(
                int(winner == team1)
            )

            team_history[team2].append(
                int(winner == team2)
            )

            pair_key = tuple(sorted([team1, team2]))

            head_to_head[pair_key][winner] += 1

            venue_history[venue][team1][1] += 1
            venue_history[venue][team2][1] += 1

            if winner == team1:
                venue_history[venue][team1][0] += 1
            else:
                venue_history[venue][team2][0] += 1

    # 5. Create final dataset

    features = pd.DataFrame(feature_rows)

    if features.empty:
        raise ValueError("No completed matches available.")

    features = features.reset_index(drop=True)

    # 6. Validate

    missing_values = int(
        features.isna().sum().sum()
    )

    duplicate_match_ids = int(
        features["match_id"].duplicated().sum()
    )

    invalid_targets = int(
        (~features["team1_won"].isin([0, 1])).sum()
    )

    target_consistency_errors = int(
        (
            (
                (features["team1_won"] == 1)
                & (features["winner"] != features["team1"])
            )
            |
            (
                (features["team1_won"] == 0)
                & (features["winner"] != features["team2"])
            )
        ).sum()
    )

    chronological_order_valid = (
        pd.to_datetime(
            features["match_date"]
        ).is_monotonic_increasing
    )

    # 7. Save

    features.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # 8. Report

    report = [
        "=" * 70,
        "IPL MATCH FEATURE ENGINEERING REPORT",
        "=" * 70,
        "",
        f"Valid dated match records: {original_valid_matches}",
        f"Completed matches used: {len(features)}",
        f"Matches skipped: {skipped_matches}",
        f"Generated columns: {len(features.columns)}",
        "",
        "VALIDATION RESULTS",
        "-" * 70,
        f"Missing values: {missing_values}",
        f"Duplicate match IDs: {duplicate_match_ids}",
        f"Invalid targets: {invalid_targets}",
        f"Target consistency errors: {target_consistency_errors}",
        f"Chronological order valid: {chronological_order_valid}",
        "",
        "SAME-DAY LEAKAGE PREVENTION",
        "-" * 70,
        "Features for all matches on a date are calculated",
        "before any results from that date update history.",
        "",
        "TARGET DISTRIBUTION",
        "-" * 70,
        features["team1_won"].value_counts().to_string(),
        "",
        "FEATURE COLUMNS",
        "-" * 70,
        "\n".join(features.columns.tolist()),
        "",
        "OUTPUT FILE",
        "-" * 70,
        str(OUTPUT_FILE),
    ]

    REPORT_FILE.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    # 9. Summary

    print("\n" + "=" * 70)
    print("MATCH FEATURE ENGINEERING COMPLETED")
    print("=" * 70)

    print("Completed matches:", len(features))
    print("Skipped matches:", skipped_matches)
    print("Missing values:", missing_values)
    print("Duplicate IDs:", duplicate_match_ids)
    print("Invalid targets:", invalid_targets)
    print("Target consistency errors:", target_consistency_errors)
    print("Chronological order valid:", chronological_order_valid)

    print("\nTarget distribution:")
    print(features["team1_won"].value_counts())

    print("\nSame-day leakage prevention: ENABLED")

    print("\nSaved:")
    print(OUTPUT_FILE)
    print(REPORT_FILE)


if __name__ == "__main__":
    main()
