
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd


# ============================================================
# IPL MATCH PREDICTION ENGINE
# Core model: Pre-toss Decision Tree + KNN Hybrid
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "data" / "processed" / "matches_clean.csv"

MODEL_DIR = ROOT / "models" / "pre_toss_hybrid"

HYBRID_FILE = MODEL_DIR / "pre_toss_hybrid_dt_knn.joblib"
METADATA_FILE = MODEL_DIR / "pre_toss_hybrid_metadata.json"

PLAYING_XI_FILE = (
    ROOT / "results" / "optimization" / "optimal_playing_xi.csv"
)

TEAM_ALIASES = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiant": "Rising Pune Supergiants",
}

INITIAL_RATING = 1500.0
K_FACTOR = 32.0


# ============================================================
# TEAM NAME NORMALIZATION
# ============================================================

def normalize_team(name):
    name = str(name).strip()
    return TEAM_ALIASES.get(name, name)


# ============================================================
# ELO FUNCTIONS
# ============================================================

def expected_score(rating_a, rating_b):
    return 1.0 / (
        1.0 + 10.0 ** ((rating_b - rating_a) / 400.0)
    )


def calculate_elo_ratings(matches):

    ratings = {}

    teams = set(matches["team1"]) | set(matches["team2"])

    for team in teams:
        ratings[team] = INITIAL_RATING

    matches = matches.sort_values(
        ["date", "id"],
        kind="stable"
    )

    for match_date, daily_matches in matches.groupby(
        "date",
        sort=True
    ):

        daily_deltas = {}

        for _, match in daily_matches.iterrows():

            team1 = match["team1"]
            team2 = match["team2"]

            rating1 = ratings.get(team1, INITIAL_RATING)
            rating2 = ratings.get(team2, INITIAL_RATING)

            expected1 = expected_score(rating1, rating2)

            actual1 = int(match["winner"] == team1)
            actual2 = 1 - actual1

            delta1 = K_FACTOR * (actual1 - expected1)
            delta2 = K_FACTOR * (actual2 - (1 - expected1))

            daily_deltas[team1] = (
                daily_deltas.get(team1, 0.0) + delta1
            )

            daily_deltas[team2] = (
                daily_deltas.get(team2, 0.0) + delta2
            )

        # Update only after all matches on this date.
        for team, delta in daily_deltas.items():
            ratings[team] = ratings.get(
                team, INITIAL_RATING
            ) + delta

    return ratings


# ============================================================
# HISTORICAL FEATURE CALCULATION
# ============================================================

def safe_rate(wins, total):
    if total == 0:
        return 0.0
    return wins / total


def get_recent_form(results, window=5):

    recent = results[-window:]

    if not recent:
        return 0, 0.0

    wins = sum(recent)
    rate = wins / len(recent)

    return wins, rate


def calculate_match_features(
    matches,
    team1,
    team2,
    venue,
    prediction_date
):

    # Strictly exclude matches on or after prediction date.
    history = matches[
        matches["date"] < prediction_date
    ].copy()

    if history.empty:
        raise ValueError(
            "No historical matches are available before this date."
        )

    team_history = {}
    h2h_history = {}
    venue_history = {}

    for _, match in history.sort_values(
        ["date", "id"],
        kind="stable"
    ).iterrows():

        t1 = match["team1"]
        t2 = match["team2"]
        winner = match["winner"]

        team_history.setdefault(t1, [])
        team_history.setdefault(t2, [])

        team_history[t1].append(int(winner == t1))
        team_history[t2].append(int(winner == t2))

        pair = tuple(sorted([t1, t2]))

        h2h_history.setdefault(pair, {})
        h2h_history[pair][winner] = (
            h2h_history[pair].get(winner, 0) + 1
        )

        match_venue = match["venue"]

        venue_history.setdefault(match_venue, {})
        venue_history[match_venue].setdefault(t1, [0, 0])
        venue_history[match_venue].setdefault(t2, [0, 0])

        venue_history[match_venue][t1][1] += 1
        venue_history[match_venue][t2][1] += 1

        if winner == t1:
            venue_history[match_venue][t1][0] += 1
        else:
            venue_history[match_venue][t2][0] += 1

    # Team 1 history
    results1 = team_history.get(team1, [])

    team1_matches = len(results1)
    team1_wins = sum(results1)

    team1_recent_wins, team1_recent_rate = (
        get_recent_form(results1)
    )

    team1_win_rate = safe_rate(
        team1_wins,
        team1_matches
    )

    # Team 2 history
    results2 = team_history.get(team2, [])

    team2_matches = len(results2)
    team2_wins = sum(results2)

    team2_recent_wins, team2_recent_rate = (
        get_recent_form(results2)
    )

    team2_win_rate = safe_rate(
        team2_wins,
        team2_matches
    )

    # Head-to-head
    pair = tuple(sorted([team1, team2]))
    pair_history = h2h_history.get(pair, {})

    team1_h2h_wins = pair_history.get(team1, 0)
    team2_h2h_wins = pair_history.get(team2, 0)

    h2h_matches = team1_h2h_wins + team2_h2h_wins

    team1_h2h_rate = safe_rate(
        team1_h2h_wins,
        h2h_matches
    )

    team2_h2h_rate = safe_rate(
        team2_h2h_wins,
        h2h_matches
    )

    # Venue history
    venue_stats = venue_history.get(venue, {})

    team1_venue = venue_stats.get(team1, [0, 0])
    team2_venue = venue_stats.get(team2, [0, 0])

    team1_venue_wins, team1_venue_matches = team1_venue
    team2_venue_wins, team2_venue_matches = team2_venue

    team1_venue_rate = safe_rate(
        team1_venue_wins,
        team1_venue_matches
    )

    team2_venue_rate = safe_rate(
        team2_venue_wins,
        team2_venue_matches
    )

    # Elo ratings using all completed historical matches.
    ratings = calculate_elo_ratings(history)

    team1_elo = ratings.get(team1, INITIAL_RATING)
    team2_elo = ratings.get(team2, INITIAL_RATING)

    elo_difference = team1_elo - team2_elo

    team1_elo_probability = expected_score(
        team1_elo,
        team2_elo
    )

    average_team_elo = (
        team1_elo + team2_elo
    ) / 2

    # Final engineered feature dictionary.
    features = {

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

        "team1_elo_before": team1_elo,
        "team2_elo_before": team2_elo,

        "elo_difference": elo_difference,

        "team1_elo_expected_win_probability": (
            team1_elo_probability
        ),

        "historical_win_rate_difference": (
            team1_win_rate - team2_win_rate
        ),

        "historical_wins_difference": (
            team1_wins - team2_wins
        ),

        "matches_played_difference": (
            team1_matches - team2_matches
        ),

        "recent_form_difference": (
            team1_recent_rate - team2_recent_rate
        ),

        "recent_wins_difference": (
            team1_recent_wins - team2_recent_wins
        ),

        "h2h_win_rate_difference": (
            team1_h2h_rate - team2_h2h_rate
        ),

        "h2h_wins_difference": (
            team1_h2h_wins - team2_h2h_wins
        ),

        "venue_win_rate_difference": (
            team1_venue_rate - team2_venue_rate
        ),

        "venue_experience_difference": (
            team1_venue_matches - team2_venue_matches
        ),

        "average_team_elo": average_team_elo,
    }

    return features


# ============================================================
# MODEL LOADING
# ============================================================

def load_model():

    if not HYBRID_FILE.exists():
        raise FileNotFoundError(HYBRID_FILE)

    if not METADATA_FILE.exists():
        raise FileNotFoundError(METADATA_FILE)

    hybrid = joblib.load(HYBRID_FILE)

    with open(METADATA_FILE, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    if not isinstance(hybrid, dict):
        raise TypeError("Hybrid model artifact must be a dictionary.")

    required_keys = [
        "decision_tree",
        "knn",
        "voting",
        "tree_weight",
        "knn_weight",
        "threshold",
        "features",
    ]

    missing = [
        key for key in required_keys
        if key not in hybrid
    ]

    if missing:
        raise ValueError(
            f"Hybrid artifact is missing keys: {missing}"
        )

    if hybrid["voting"] != "soft":
        raise ValueError("Expected soft voting configuration.")

    if hybrid["features"] != metadata["features"]:
        raise ValueError(
            "Feature order mismatch between model and metadata."
        )

    if len(metadata["features"]) != metadata["feature_count"]:
        raise ValueError("Metadata feature count is inconsistent.")

    return hybrid, metadata


# ============================================================
# PREDICTION
# ============================================================

def predict_match(
    hybrid,
    metadata,
    matches,
    team1,
    team2,
    venue,
    prediction_date
):

    team1 = normalize_team(team1)
    team2 = normalize_team(team2)

    if team1 == team2:
        raise ValueError("Team 1 and Team 2 must be different.")

    if team1 not in set(matches["team1"]) | set(matches["team2"]):
        raise ValueError(
            f"No historical records found for {team1}."
        )

    if team2 not in set(matches["team1"]) | set(matches["team2"]):
        raise ValueError(
            f"No historical records found for {team2}."
        )

    features = calculate_match_features(
        matches,
        team1,
        team2,
        venue,
        prediction_date
    )

    feature_names = metadata["features"]

    if list(features.keys()) != feature_names:
        raise ValueError(
            "Generated feature order does not match model metadata."
        )

    X = pd.DataFrame(
        [[features[name] for name in feature_names]],
        columns=feature_names
    )

    if X.isna().any().any():
        raise ValueError("Missing values in prediction features.")

    tree = hybrid["decision_tree"]
    knn = hybrid["knn"]

    tree_classes = list(tree.classes_)
    knn_classes = list(knn.classes_)

    if 1 not in tree_classes or 1 not in knn_classes:
        raise ValueError("Both models must support class 1.")

    tree_probability = tree.predict_proba(X)[
        0, tree_classes.index(1)
    ]

    knn_probability = knn.predict_proba(X)[
        0, knn_classes.index(1)
    ]

    tree_weight = hybrid["tree_weight"]
    knn_weight = hybrid["knn_weight"]

    hybrid_probability = (
        tree_weight * tree_probability
        + knn_weight * knn_probability
    ) / (tree_weight + knn_weight)

    threshold = hybrid["threshold"]

    team1_wins = hybrid_probability >= threshold

    team1_percentage = hybrid_probability * 100
    team2_percentage = (1 - hybrid_probability) * 100

    return {
        "team1": team1,
        "team2": team2,
        "venue": venue,
        "date": prediction_date.strftime("%Y-%m-%d"),
        "team1_probability": team1_percentage,
        "team2_probability": team2_percentage,
        "predicted_winner": (
            team1 if team1_wins else team2
        ),
        "tree_probability": tree_probability * 100,
        "knn_probability": knn_probability * 100,
        "hybrid_probability": hybrid_probability * 100,
        "threshold": threshold,
        "features": features,
    }


# ============================================================
# DISPLAY PLAYING XI REFERENCE
# ============================================================

def display_playing_xi_reference():

    if not PLAYING_XI_FILE.exists():
        print("\nPlaying XI reference file not found.")
        return

    xi = pd.read_csv(PLAYING_XI_FILE)

    print("\n" + "=" * 65)
    print("2024 OPTIMIZED PLAYING XI - GENERAL REFERENCE")
    print("=" * 65)

    print(
        xi[
            ["selection_number", "player", "role", "selection_score"]
        ].to_string(index=False)
    )

    print(
        "\nNote: This is a historical, dataset-wide selection. "
        "It is not a verified lineup for either predicted team."
    )


# ============================================================
# MAIN APPLICATION
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("IPL MATCH WIN PROBABILITY PREDICTION ENGINE")
    print("Decision Tree + KNN Hybrid")
    print("=" * 65)

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Historical dataset not found: {DATA_FILE}"
        )

    matches = pd.read_csv(DATA_FILE)

    required_columns = [
        "id",
        "date",
        "team1",
        "team2",
        "winner",
        "venue",
    ]

    missing = [
        col for col in required_columns
        if col not in matches.columns
    ]

    if missing:
        raise ValueError(
            f"Historical dataset is missing columns: {missing}"
        )

    matches["date"] = pd.to_datetime(
        matches["date"],
        errors="coerce"
    )

    matches = matches.dropna(
        subset=["date", "team1", "team2", "winner"]
    ).copy()

    for column in ["team1", "team2", "winner"]:
        matches[column] = matches[column].apply(normalize_team)

    matches["venue"] = (
        matches["venue"]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
    )

    matches = matches[
        matches["winner"].isin(
            matches["team1"]
        )
        | matches["winner"].isin(
            matches["team2"]
        )
    ].copy()

    hybrid, metadata = load_model()

    print("\nHistorical matches loaded:", len(matches))
    print("Model features:", len(metadata["features"]))
    print("Model voting:", hybrid["voting"])
    print("Tree weight:", hybrid["tree_weight"])
    print("KNN weight:", hybrid["knn_weight"])
    print("Prediction threshold:", hybrid["threshold"])

    print("\nAVAILABLE TEAMS:")

    available_teams = sorted(
        set(matches["team1"]) | set(matches["team2"])
    )

    for team in available_teams:
        print(" -", team)

    print("\nAVAILABLE VENUES:")

    available_venues = sorted(
        matches["venue"].unique()
    )

    for item in available_venues:
        print(" -", item)

    print("\nENTER UPCOMING MATCH DETAILS")

    team1 = input("\nTeam 1: ").strip()
    team2 = input("Team 2: ").strip()
    venue = input("Venue (use an available venue): ").strip()

    date_input = input(
        "Match date (YYYY-MM-DD): "
    ).strip()

    prediction_date = pd.to_datetime(
        date_input,
        format="%Y-%m-%d",
        errors="raise"
    )

    if prediction_date <= matches["date"].max():
        raise ValueError(
            "Enter a date later than the latest historical match "
            f"({matches['date'].max().date()})."
        )

    result = predict_match(
        hybrid,
        metadata,
        matches,
        team1,
        team2,
        venue,
        prediction_date
    )

    print("\n" + "=" * 65)
    print("MATCH PREDICTION RESULT")
    print("=" * 65)

    print("Date:", result["date"])
    print("Venue:", result["venue"])

    print("\nTEAM 1:", result["team1"])
    print("TEAM 2:", result["team2"])

    print("\nMODEL PROBABILITIES")
    print(
        f"Decision Tree: "
        f"{result['tree_probability']:.2f}% for Team 1"
    )
    print(
        f"KNN: "
        f"{result['knn_probability']:.2f}% for Team 1"
    )

    print("\nFINAL HYBRID WIN PROBABILITY")

    print(
        f"{result['team1']}: "
        f"{result['team1_probability']:.2f}%"
    )

    print(
        f"{result['team2']}: "
        f"{result['team2_probability']:.2f}%"
    )

    print("\nPREDICTED WINNER:")
    print(">>>", result["predicted_winner"], "<<<")

    print("\n" + "=" * 65)
    print("PREDICTION COMPLETED")
    print("=" * 65)

    show_xi = input(
        "\nDisplay the general 2024 optimized XI reference? (y/n): "
    ).strip().lower()

    if show_xi == "y":
        display_playing_xi_reference()


if __name__ == "__main__":
    main()
