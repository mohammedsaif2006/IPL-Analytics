
from pathlib import Path
from collections import defaultdict

import pandas as pd


# ============================================================
# IPL NORMALIZED MATCH FEATURE ENGINEERING
# Core models: Decision Tree + KNN
# Prediction stages: Pre-toss and Post-toss
# Same-day leakage prevention: Enabled
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

INPUT_FILE = DATA_DIR / "matches_clean.csv"
OUTPUT_FILE = DATA_DIR / "match_features_normalized.csv"
REPORT_FILE = RESULTS_DIR / "normalized_features_report.txt"


# ============================================================
# HISTORICAL FRANCHISE NAME NORMALIZATION
# ============================================================

TEAM_ALIASES = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiant": "Rising Pune Supergiants",
}


def normalize_team(name):
    if pd.isna(name):
        return name

    name = str(name).strip()

    return TEAM_ALIASES.get(name, name)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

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


# ============================================================
# MAIN FEATURE ENGINEERING
# ============================================================

def main():

    print("=" * 70)
    print("IPL NORMALIZED MATCH FEATURE ENGINEERING")
    print("Same-day leakage prevention enabled")
    print("=" * 70)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # 1. LOAD DATA
    # --------------------------------------------------------

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    matches = pd.read_csv(INPUT_FILE)

    required_columns = [
        "id",
        "date",
        "team1",
        "team2",
        "winner",
        "venue",
        "city",
        "season",
        "toss_winner",
        "toss_decision",
    ]

    missing_columns = [
        col for col in required_columns
        if col not in matches.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    print("Loaded matches:", len(matches))

    # --------------------------------------------------------
    # 2. CLEAN DATA
    # --------------------------------------------------------

    matches["date"] = pd.to_datetime(
        matches["date"],
        errors="coerce"
    )

    string_columns = [
        "team1",
        "team2",
        "winner",
        "toss_winner",
        "toss_decision",
        "venue",
        "city",
        "season",
    ]

    for col in string_columns:
        matches[col] = (
            matches[col]
            .astype("string")
            .str.strip()
        )

    # Preserve original names for audit purposes.

    matches["team1_original"] = matches["team1"]
    matches["team2_original"] = matches["team2"]
    matches["toss_winner_original"] = matches["toss_winner"]

    # --------------------------------------------------------
    # 3. NORMALIZE FRANCHISE NAMES
    # --------------------------------------------------------

    for col in [
        "team1",
        "team2",
        "winner",
        "toss_winner",
    ]:
        matches[col] = matches[col].apply(normalize_team)

    print("\nFranchise normalization completed.")

    for old_name, new_name in TEAM_ALIASES.items():
        print(f"{old_name} -> {new_name}")

    # --------------------------------------------------------
    # 4. VALIDATE MATCH RECORDS
    # --------------------------------------------------------

    matches = matches.dropna(
        subset=[
            "date",
            "team1",
            "team2",
            "winner",
            "toss_winner",
            "toss_decision",
        ]
    ).copy()

    # Correct row-wise validation.
    # Each winner must be one of the two participating teams.

    valid_winner = (
        (matches["winner"] == matches["team1"])
        | (matches["winner"] == matches["team2"])
    )

    valid_toss_winner = (
        (matches["toss_winner"] == matches["team1"])
        | (matches["toss_winner"] == matches["team2"])
    )

    valid_different_teams = (
        matches["team1"] != matches["team2"]
    )

    matches = matches[
        valid_winner
        & valid_toss_winner
        & valid_different_teams
    ].copy()

    # Normalize toss decision values.

    matches["toss_decision"] = (
        matches["toss_decision"]
        .str.lower()
    )

    matches = matches[
        matches["toss_decision"].isin(["bat", "field"])
    ].copy()

    matches = matches.sort_values(
        ["date", "id"],
        kind="stable"
    ).reset_index(drop=True)

    print("\nValid matches:", len(matches))

    # --------------------------------------------------------
    # 5. INITIALIZE HISTORICAL RECORDS
    # --------------------------------------------------------

    team_history = defaultdict(list)

    head_to_head = defaultdict(
        lambda: defaultdict(int)
    )

    venue_history = defaultdict(
        lambda: defaultdict(lambda: [0, 0])
    )

    feature_rows = []

    # --------------------------------------------------------
    # 6. PROCESS MATCHES DATE BY DATE
    # --------------------------------------------------------

    print("\nGenerating historical features...")

    for match_date, daily_matches in matches.groupby(
        "date",
        sort=True
    ):

        daily_updates = []

        # All matches on this date use only results
        # from strictly earlier dates.

        for _, match in daily_matches.iterrows():

            match_id = match["id"]

            team1 = match["team1"]
            team2 = match["team2"]

            winner = match["winner"]

            venue = (
                match["venue"]
                if pd.notna(match["venue"])
                and str(match["venue"]).strip()
                else "Unknown"
            )

            city = (
                match["city"]
                if pd.notna(match["city"])
                and str(match["city"]).strip()
                else "Unknown"
            )

            season = (
                str(match["season"])
                if pd.notna(match["season"])
                else "Unknown"
            )

            # -----------------------------------------------
            # TEAM 1 HISTORICAL STATISTICS
            # -----------------------------------------------

            team1_results = team_history[team1]

            team1_matches = len(team1_results)
            team1_wins = sum(team1_results)

            team1_recent_wins, team1_recent_rate = (
                get_recent_form(team1_results)
            )

            team1_win_rate = safe_rate(
                team1_wins,
                team1_matches
            )

            # -----------------------------------------------
            # TEAM 2 HISTORICAL STATISTICS
            # -----------------------------------------------

            team2_results = team_history[team2]

            team2_matches = len(team2_results)
            team2_wins = sum(team2_results)

            team2_recent_wins, team2_recent_rate = (
                get_recent_form(team2_results)
            )

            team2_win_rate = safe_rate(
                team2_wins,
                team2_matches
            )

            # -----------------------------------------------
            # HEAD-TO-HEAD STATISTICS
            # -----------------------------------------------

            pair_key = tuple(
                sorted([team1, team2])
            )

            team1_h2h_wins = (
                head_to_head[pair_key][team1]
            )

            team2_h2h_wins = (
                head_to_head[pair_key][team2]
            )

            h2h_matches = (
                team1_h2h_wins
                + team2_h2h_wins
            )

            team1_h2h_rate = safe_rate(
                team1_h2h_wins,
                h2h_matches
            )

            team2_h2h_rate = safe_rate(
                team2_h2h_wins,
                h2h_matches
            )

            # -----------------------------------------------
            # VENUE STATISTICS
            # -----------------------------------------------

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

            # -----------------------------------------------
            # TOSS INFORMATION
            # -----------------------------------------------

            toss_winner = match["toss_winner"]

            toss_winner_is_team1 = int(
                toss_winner == team1
            )

            toss_decision = match["toss_decision"]

            # -----------------------------------------------
            # CONSTRUCT FEATURE ROW
            # -----------------------------------------------

            row = {

                "match_id": match_id,

                "match_date": match_date.strftime(
                    "%Y-%m-%d"
                ),

                "season": season,

                "venue": str(venue),

                "city": str(city),

                "team1": str(team1),

                "team2": str(team2),

                # Team performance

                "team1_matches_before": team1_matches,

                "team2_matches_before": team2_matches,

                "team1_wins_before": team1_wins,

                "team2_wins_before": team2_wins,

                "team1_win_rate": team1_win_rate,

                "team2_win_rate": team2_win_rate,

                # Recent form

                "team1_recent_wins": team1_recent_wins,

                "team2_recent_wins": team2_recent_wins,

                "team1_recent_win_rate": team1_recent_rate,

                "team2_recent_win_rate": team2_recent_rate,

                # Head-to-head

                "h2h_matches_before": h2h_matches,

                "team1_h2h_wins": team1_h2h_wins,

                "team2_h2h_wins": team2_h2h_wins,

                "team1_h2h_win_rate": team1_h2h_rate,

                "team2_h2h_win_rate": team2_h2h_rate,

                # Venue performance

                "team1_venue_matches": team1_venue_matches,

                "team2_venue_matches": team2_venue_matches,

                "team1_venue_win_rate": team1_venue_rate,

                "team2_venue_win_rate": team2_venue_rate,

                # Post-toss features

                "toss_winner": str(toss_winner),

                "toss_winner_is_team1": toss_winner_is_team1,

                "toss_decision": str(toss_decision),

                # Original names for auditing

                "team1_original": str(
                    match["team1_original"]
                ),

                "team2_original": str(
                    match["team2_original"]
                ),

                "toss_winner_original": str(
                    match["toss_winner_original"]
                ),

                # Target columns - never use as input features

                "winner": str(winner),

                "team1_won": int(winner == team1),
            }

            feature_rows.append(row)

            # Queue updates; do not update shared history yet.

            daily_updates.append({
                "team1": team1,
                "team2": team2,
                "winner": winner,
                "venue": venue,
            })

        # -----------------------------------------------
        # UPDATE HISTORY AFTER THE ENTIRE DATE
        # -----------------------------------------------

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

            pair_key = tuple(
                sorted([team1, team2])
            )

            head_to_head[pair_key][winner] += 1

            venue_history[venue][team1][1] += 1
            venue_history[venue][team2][1] += 1

            if winner == team1:

                venue_history[venue][team1][0] += 1

            else:

                venue_history[venue][team2][0] += 1

    # --------------------------------------------------------
    # 7. CREATE FINAL DATASET
    # --------------------------------------------------------

    features = pd.DataFrame(feature_rows)

    if features.empty:
        raise ValueError(
            "No completed matches available."
        )

    features = features.reset_index(drop=True)

    # --------------------------------------------------------
    # 8. VALIDATION
    # --------------------------------------------------------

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

    valid_toss_winners = (
        (features["toss_winner"] == features["team1"])
        |
        (features["toss_winner"] == features["team2"])
    )

    invalid_toss_winners = int(
        (~valid_toss_winners).sum()
    )

    if (
        missing_values
        or duplicate_match_ids
        or invalid_targets
        or target_consistency_errors
        or invalid_toss_winners
        or not chronological_order_valid
    ):
        raise ValueError(
            "Feature validation failed. "
            f"Missing={missing_values}, "
            f"Duplicates={duplicate_match_ids}, "
            f"Invalid targets={invalid_targets}, "
            f"Target errors={target_consistency_errors}, "
            f"Invalid toss winners={invalid_toss_winners}, "
            f"Chronological={chronological_order_valid}"
        )

    # --------------------------------------------------------
    # 9. SAVE DATASET
    # --------------------------------------------------------

    features.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # --------------------------------------------------------
    # 10. GENERATE REPORT
    # --------------------------------------------------------

    report = [

        "=" * 70,

        "IPL NORMALIZED MATCH FEATURE ENGINEERING REPORT",

        "=" * 70,

        "",

        f"Completed matches: {len(features)}",

        f"Generated columns: {len(features.columns)}",

        "",

        "VALIDATION RESULTS",

        "-" * 70,

        f"Missing values: {missing_values}",

        f"Duplicate match IDs: {duplicate_match_ids}",

        f"Invalid targets: {invalid_targets}",

        f"Target consistency errors: {target_consistency_errors}",

        f"Invalid toss winners: {invalid_toss_winners}",

        f"Chronological order valid: {chronological_order_valid}",

        "",

        "FRANCHISE NAME NORMALIZATION",

        "-" * 70,

        *[
            f"{old} -> {new}"
            for old, new in TEAM_ALIASES.items()
        ],

        "",

        "TARGET DISTRIBUTION",

        "-" * 70,

        features["team1_won"].value_counts().to_string(),

        "",

        "TOSS DECISION DISTRIBUTION",

        "-" * 70,

        features["toss_decision"].value_counts().to_string(),

        "",

        "SAME-DAY LEAKAGE PREVENTION",

        "-" * 70,

        "All matches on a date use historical results",

        "from dates strictly before that date.",

        "History is updated only after all matches",

        "for the date have their features calculated.",

        "",

        "OUTPUT FILE",

        "-" * 70,

        str(OUTPUT_FILE),

    ]

    REPORT_FILE.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # 11. FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print("NORMALIZED FEATURE GENERATION COMPLETED")

    print("=" * 70)

    print("Completed matches:", len(features))

    print("Generated columns:", len(features.columns))

    print("Missing values:", missing_values)

    print("Duplicate match IDs:", duplicate_match_ids)

    print("Invalid targets:", invalid_targets)

    print("Target consistency errors:", target_consistency_errors)

    print("Invalid toss winners:", invalid_toss_winners)

    print("Chronological order valid:", chronological_order_valid)

    print("\nTarget distribution:")

    print(features["team1_won"].value_counts())

    print("\nToss decision distribution:")

    print(features["toss_decision"].value_counts())

    print("\nSame-day leakage prevention: ENABLED")

    print("\nSaved dataset:")

    print(OUTPUT_FILE)

    print("\nSaved report:")

    print(REPORT_FILE)


if __name__ == "__main__":
    main()
