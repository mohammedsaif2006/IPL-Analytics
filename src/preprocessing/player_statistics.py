
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "results"

DELIVERIES_FILE = DATA_DIR / "deliveries_clean.csv"
MATCHES_FILE = DATA_DIR / "matches_clean.csv"

PLAYER_OUTPUT = DATA_DIR / "player_performance.csv"
SEASON_OUTPUT = DATA_DIR / "player_season_performance.csv"
REPORT_OUTPUT = RESULTS_DIR / "player_statistics_report.txt"


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def safe_divide(numerator, denominator):
    """Divide safely and return zero when denominator is zero."""

    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)

    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=float),
        where=denominator != 0
    )


def clean_text(series):
    """Normalize text columns without converting missing values to text."""

    return series.astype("string").str.strip()


def main():

    print("=" * 65)
    print("IPL PLAYER PERFORMANCE ANALYSIS")
    print("=" * 65)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # 1. LOAD DATASETS
    # --------------------------------------------------------

    print("\nLoading processed datasets...")

    if not DELIVERIES_FILE.exists():
        raise FileNotFoundError(
            f"File not found: {DELIVERIES_FILE}"
        )

    if not MATCHES_FILE.exists():
        raise FileNotFoundError(
            f"File not found: {MATCHES_FILE}"
        )

    deliveries = pd.read_csv(DELIVERIES_FILE)
    matches = pd.read_csv(MATCHES_FILE)

    print(f"Delivery records: {len(deliveries)}")
    print(f"Match records: {len(matches)}")

    required_delivery_columns = [
        "match_id",
        "inning",
        "batter",
        "bowler",
        "non_striker",
        "batsman_runs",
        "total_runs",
        "extra_runs",
        "extras_type",
        "is_wicket",
        "player_dismissed",
        "dismissal_kind"
    ]

    required_match_columns = ["id", "season"]

    for column in required_delivery_columns:
        if column not in deliveries.columns:
            raise ValueError(
                f"Missing required delivery column: {column}"
            )

    for column in required_match_columns:
        if column not in matches.columns:
            raise ValueError(
                f"Missing required match column: {column}"
            )

    # --------------------------------------------------------
    # 2. CLEAN AND PREPARE DATA
    # --------------------------------------------------------

    print("\nPreparing player data...")

    text_columns = [
        "batter",
        "bowler",
        "non_striker",
        "extras_type",
        "player_dismissed",
        "dismissal_kind"
    ]

    for column in text_columns:
        deliveries[column] = clean_text(deliveries[column])

    matches["season"] = clean_text(matches["season"])

    numeric_columns = [
        "batsman_runs",
        "total_runs",
        "extra_runs",
        "is_wicket",
        "inning"
    ]

    for column in numeric_columns:
        deliveries[column] = pd.to_numeric(
            deliveries[column],
            errors="coerce"
        ).fillna(0)

    deliveries["extras_type"] = (
        deliveries["extras_type"]
        .fillna("")
        .str.lower()
        .str.strip()
    )

    deliveries["dismissal_kind"] = (
        deliveries["dismissal_kind"]
        .fillna("")
        .str.lower()
        .str.strip()
    )

    # Add season to each delivery record.
    deliveries = deliveries.merge(
        matches[["id", "season"]].rename(
            columns={"id": "match_id"}
        ),
        on="match_id",
        how="left",
        validate="many_to_one"
    )

    # --------------------------------------------------------
    # 3. BATTING STATISTICS
    # --------------------------------------------------------

    print("\nCalculating batting statistics...")

    # Total runs scored by each batter.
    batting_runs = (
        deliveries.groupby("batter")["batsman_runs"]
        .sum()
        .reset_index(name="runs")
        .rename(columns={"batter": "player"})
    )

    # Fours.
    fours = (
        deliveries[deliveries["batsman_runs"] == 4]
        .groupby("batter")
        .size()
        .reset_index(name="fours")
        .rename(columns={"batter": "player"})
    )

    # Sixes.
    sixes = (
        deliveries[deliveries["batsman_runs"] == 6]
        .groupby("batter")
        .size()
        .reset_index(name="sixes")
        .rename(columns={"batter": "player"})
    )

    # Balls faced: wides do not count as balls faced.
    balls_faced_data = deliveries[
        deliveries["extras_type"] != "wides"
    ]

    balls_faced = (
        balls_faced_data.groupby("batter")
        .size()
        .reset_index(name="balls_faced")
        .rename(columns={"batter": "player"})
    )

    # Player dismissals.
    dismissed = deliveries[
        deliveries["player_dismissed"].notna()
        & (
            deliveries["dismissal_kind"]
            != "retired hurt"
        )
    ]

    dismissals = (
        dismissed.groupby("player_dismissed")
        .size()
        .reset_index(name="dismissals")
        .rename(
            columns={"player_dismissed": "player"}
        )
    )

    batting_stats = batting_runs.merge(
        fours, on="player", how="left"
    )

    batting_stats = batting_stats.merge(
        sixes, on="player", how="left"
    )

    batting_stats = batting_stats.merge(
        balls_faced, on="player", how="left"
    )

    batting_stats = batting_stats.merge(
        dismissals, on="player", how="left"
    )

    batting_stats[
        ["fours", "sixes", "balls_faced", "dismissals"]
    ] = batting_stats[
        ["fours", "sixes", "balls_faced", "dismissals"]
    ].fillna(0)

    batting_stats["batting_average"] = safe_divide(
        batting_stats["runs"],
        batting_stats["dismissals"]
    )

    batting_stats["strike_rate"] = (
        safe_divide(
            batting_stats["runs"] * 100,
            batting_stats["balls_faced"]
        )
    )

    batting_stats["boundary_runs"] = (
        batting_stats["fours"] * 4
        + batting_stats["sixes"] * 6
    )

    # --------------------------------------------------------
    # 4. BOWLING STATISTICS
    # --------------------------------------------------------

    print("Calculating bowling statistics...")

    # Legal deliveries exclude wides and no-balls.
    illegal_extras = [
        "wides",
        "noballs",
        "no ball",
        "noballs "
    ]

    legal_balls_data = deliveries[
        ~deliveries["extras_type"].isin(illegal_extras)
    ]

    legal_balls = (
        legal_balls_data.groupby("bowler")
        .size()
        .reset_index(name="legal_balls")
        .rename(columns={"bowler": "player"})
    )

    # Runs charged to the bowler.
    # Byes, leg-byes and penalty runs are not charged.
    non_bowler_extras = [
        "byes",
        "legbyes",
        "penalty"
    ]

    bowling_data = deliveries.copy()

    bowling_data["bowler_runs"] = np.where(
        bowling_data["extras_type"].isin(
            non_bowler_extras
        ),
        bowling_data["total_runs"]
        - bowling_data["extra_runs"],
        bowling_data["total_runs"]
    )

    bowling_runs = (
        bowling_data.groupby("bowler")["bowler_runs"]
        .sum()
        .reset_index(name="runs_conceded")
        .rename(columns={"bowler": "player"})
    )

    # Wickets credited to the bowler.
    bowler_wicket_kinds = [
        "bowled",
        "caught",
        "caught and bowled",
        "lbw",
        "stumped",
        "hit wicket"
    ]

    bowler_wickets_data = deliveries[
        deliveries["dismissal_kind"].isin(
            bowler_wicket_kinds
        )
    ]

    wickets = (
        bowler_wickets_data.groupby("bowler")
        .size()
        .reset_index(name="wickets")
        .rename(columns={"bowler": "player"})
    )

    bowling_stats = legal_balls.merge(
        bowling_runs,
        on="player",
        how="outer"
    )

    bowling_stats = bowling_stats.merge(
        wickets,
        on="player",
        how="outer"
    )

    bowling_stats = bowling_stats.fillna(0)

    bowling_stats["overs"] = (
        bowling_stats["legal_balls"] // 6
        + (bowling_stats["legal_balls"] % 6) / 10
    )

    bowling_stats["economy"] = safe_divide(
        bowling_stats["runs_conceded"] * 6,
        bowling_stats["legal_balls"]
    )

    bowling_stats["bowling_average"] = safe_divide(
        bowling_stats["runs_conceded"],
        bowling_stats["wickets"]
    )

    bowling_stats["bowling_strike_rate"] = safe_divide(
        bowling_stats["legal_balls"],
        bowling_stats["wickets"]
    )

    # --------------------------------------------------------
    # 5. MATCHES PLAYED
    # --------------------------------------------------------

    print("Calculating matches played...")

    player_appearances = pd.concat(
        [
            deliveries[["match_id", "batter"]].rename(
                columns={"batter": "player"}
            ),
            deliveries[["match_id", "bowler"]].rename(
                columns={"bowler": "player"}
            ),
            deliveries[["match_id", "non_striker"]].rename(
                columns={"non_striker": "player"}
            )
        ],
        ignore_index=True
    )

    player_appearances = player_appearances.dropna(
        subset=["player"]
    ).drop_duplicates()

    matches_played = (
        player_appearances.groupby("player")["match_id"]
        .nunique()
        .reset_index(name="matches_played")
    )

    # --------------------------------------------------------
    # 6. COMBINE OVERALL PLAYER STATISTICS
    # --------------------------------------------------------

    print("Combining player statistics...")

    player_stats = batting_stats.merge(
        bowling_stats,
        on="player",
        how="outer"
    )

    player_stats = player_stats.merge(
        matches_played,
        on="player",
        how="left"
    )

    player_stats = player_stats.fillna(0)

    player_stats = player_stats.sort_values(
        by="runs",
        ascending=False
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # 7. SEASON-WISE PLAYER STATISTICS
    # --------------------------------------------------------

    print("Calculating season-wise statistics...")

    season_batting = (
        deliveries.groupby(["season", "batter"])
        .agg(
            runs=("batsman_runs", "sum"),
            fours=("batsman_runs", lambda x: (x == 4).sum()),
            sixes=("batsman_runs", lambda x: (x == 6).sum())
        )
        .reset_index()
        .rename(columns={"batter": "player"})
    )

    season_balls = (
        deliveries[
            deliveries["extras_type"] != "wides"
        ]
        .groupby(["season", "batter"])
        .size()
        .reset_index(name="balls_faced")
        .rename(columns={"batter": "player"})
    )

    season_batting = season_batting.merge(
        season_balls,
        on=["season", "player"],
        how="left"
    )

    season_batting["strike_rate"] = safe_divide(
        season_batting["runs"] * 100,
        season_batting["balls_faced"]
    )

    season_bowling = (
        bowling_data.groupby(["season", "bowler"])
        ["bowler_runs"]
        .sum()
        .reset_index(name="runs_conceded")
        .rename(columns={"bowler": "player"})
    )

    season_legal_balls = (
        legal_balls_data.groupby(["season", "bowler"])
        .size()
        .reset_index(name="legal_balls")
        .rename(columns={"bowler": "player"})
    )

    season_wickets = (
        bowler_wickets_data.groupby(["season", "bowler"])
        .size()
        .reset_index(name="wickets")
        .rename(columns={"bowler": "player"})
    )

    season_bowling = season_bowling.merge(
        season_legal_balls,
        on=["season", "player"],
        how="left"
    )

    season_bowling = season_bowling.merge(
        season_wickets,
        on=["season", "player"],
        how="left"
    )

    season_bowling = season_bowling.fillna(0)

    season_bowling["economy"] = safe_divide(
        season_bowling["runs_conceded"] * 6,
        season_bowling["legal_balls"]
    )

    season_stats = season_batting.merge(
        season_bowling,
        on=["season", "player"],
        how="outer"
    )

    season_stats = season_stats.fillna(0)

    # --------------------------------------------------------
    # 8. SAVE OUTPUT FILES
    # --------------------------------------------------------

    print("\nSaving output files...")

    player_stats.to_csv(
        PLAYER_OUTPUT,
        index=False
    )

    season_stats.to_csv(
        SEASON_OUTPUT,
        index=False
    )

    # --------------------------------------------------------
    # 9. GENERATE REPORT
    # --------------------------------------------------------

    print("Generating analysis report...")

    report_lines = [
        "=" * 65,
        "IPL PLAYER PERFORMANCE ANALYSIS REPORT",
        "=" * 65,
        "",
        f"Total delivery records: {len(deliveries)}",
        f"Total unique players: {player_stats['player'].nunique()}",
        f"Total seasons: {season_stats['season'].nunique()}",
        "",
        "TOP 10 BATSMEN BY RUNS",
        "-" * 65,
        player_stats[
            ["player", "runs", "matches_played",
             "batting_average", "strike_rate"]
        ].head(10).to_string(index=False),
        "",
        "TOP 10 BOWLERS BY WICKETS",
        "-" * 65,
        player_stats.sort_values(
            by="wickets",
            ascending=False
        )[
            ["player", "wickets", "runs_conceded",
             "economy", "bowling_average"]
        ].head(10).to_string(index=False),
        "",
        "OUTPUT FILES",
        "-" * 65,
        str(PLAYER_OUTPUT),
        str(SEASON_OUTPUT),
        ""
    ]

    REPORT_OUTPUT.write_text(
        "\n".join(report_lines),
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # 10. FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("PLAYER STATISTICS COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print(f"\nUnique players: {player_stats['player'].nunique()}")

    print("\nTop 10 batsmen:")
    print(
        player_stats[
            ["player", "runs", "batting_average", "strike_rate"]
        ].head(10).to_string(index=False)
    )

    print("\nTop 10 bowlers:")
    print(
        player_stats.sort_values(
            by="wickets",
            ascending=False
        )[
            ["player", "wickets", "economy"]
        ].head(10).to_string(index=False)
    )

    print("\nGenerated files:")
    print(f"1. {PLAYER_OUTPUT}")
    print(f"2. {SEASON_OUTPUT}")
    print(f"3. {REPORT_OUTPUT}")


if __name__ == "__main__":
    main()
