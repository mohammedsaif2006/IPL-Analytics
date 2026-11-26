
from pathlib import Path

import pandas as pd
import pulp


# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "data" / "processed" / "player_season_performance.csv"
RESULT_DIR = ROOT / "results" / "optimization"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

SQUAD_SIZE = 11
MIN_BATTERS = 3
MIN_BOWLERS = 3
MIN_ALL_ROUNDERS = 1

# Minimum contribution thresholds used for provisional roles
BATTER_MIN_RUNS = 100
BOWLER_MIN_WICKETS = 5

# --------------------------------------------------
# LOAD LATEST SEASON
# --------------------------------------------------

df = pd.read_csv(DATA_FILE)

latest_season = df["season"].dropna().iloc[-1]

players = df[df["season"] == latest_season].copy()

print(f"\nIPL PLAYING XI OPTIMIZER")
print(f"Season: {latest_season}")
print(f"Available players: {len(players)}")


# --------------------------------------------------
# CLEAN PLAYER DATA
# --------------------------------------------------

numeric_columns = [
    "runs",
    "strike_rate",
    "runs_conceded",
    "legal_balls",
    "wickets",
    "economy"
]

for column in numeric_columns:
    players[column] = pd.to_numeric(
        players[column], errors="coerce"
    ).fillna(0)

players = players.dropna(subset=["player"])
players = players.drop_duplicates(subset=["player"])


# --------------------------------------------------
# PROVISIONAL PLAYER ROLE CLASSIFICATION
# --------------------------------------------------

def classify_role(row):

    has_batting = row["runs"] >= BATTER_MIN_RUNS
    has_bowling = row["wickets"] >= BOWLER_MIN_WICKETS

    if has_batting and has_bowling:
        return "All-rounder"

    if has_bowling:
        return "Bowler"

    return "Batter"


players["role"] = players.apply(classify_role, axis=1)


# --------------------------------------------------
# PERFORMANCE SCORING
# --------------------------------------------------

# Normalize statistics to a 0-100 scale.
# Percentile ranks reduce the effect of different
# numerical ranges between batting and bowling stats.

def percentile_score(series, higher_is_better=True):

    if higher_is_better:
        return series.rank(pct=True) * 100

    return (-series).rank(pct=True) * 100


players["batting_score"] = (
    0.50 * percentile_score(players["runs"])
    + 0.30 * percentile_score(players["strike_rate"])
    + 0.20 * percentile_score(players["runs"] / (
        players["runs"].max() + 1
    ))
)

# Economy is only meaningful for players who have bowled.
players["bowling_score"] = 0.0

bowling_mask = (
    (players["wickets"] > 0)
    & (players["legal_balls"] > 0)
)

if bowling_mask.any():

    bowling_scores = (
        0.60 * percentile_score(
            players.loc[bowling_mask, "wickets"]
        )
        + 0.40 * percentile_score(
            players.loc[bowling_mask, "economy"],
            higher_is_better=False
        )
    )

    players.loc[bowling_mask, "bowling_score"] = bowling_scores

players["overall_score"] = (
    0.60 * players["batting_score"]
    + 0.40 * players["bowling_score"]
)

# Role-aware scoring:
# Batters are judged primarily by batting.
# Bowlers are judged primarily by bowling.
# All-rounders receive a combined score.

players["selection_score"] = players["overall_score"]

players.loc[
    players["role"] == "Batter", "selection_score"
] = players.loc[
    players["role"] == "Batter", "batting_score"
]

players.loc[
    players["role"] == "Bowler", "selection_score"
] = players.loc[
    players["role"] == "Bowler", "bowling_score"
]

players.loc[
    players["role"] == "All-rounder", "selection_score"
] = players.loc[
    players["role"] == "All-rounder", "overall_score"
]


# --------------------------------------------------
# CHECK ROLE AVAILABILITY
# --------------------------------------------------

role_counts = players["role"].value_counts()

print("\nROLE COUNTS:")
print(role_counts.to_string())

if role_counts.get("Batter", 0) < MIN_BATTERS:
    raise ValueError("Not enough batter candidates.")

if role_counts.get("Bowler", 0) < MIN_BOWLERS:
    raise ValueError("Not enough bowler candidates.")

if role_counts.get("All-rounder", 0) < MIN_ALL_ROUNDERS:
    raise ValueError("Not enough all-rounder candidates.")



# --------------------------------------------------
# SCIPY MILP OPTIMIZATION MODEL
# --------------------------------------------------

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

player_names = players["player"].tolist()

score_array = players["selection_score"].to_numpy(dtype=float)
role_array = players["role"].to_numpy()

# Objective: maximize total score.
# SciPy minimizes, so use negative scores.
objective = -score_array

# Binary decision variables: 0 = not selected, 1 = selected.
integrality = np.ones(len(players), dtype=int)

bounds = Bounds(
    lb=np.zeros(len(players)),
    ub=np.ones(len(players))
)

# Constraint rows:
# 1. Exactly 11 players
# 2. At least 3 batters
# 3. At least 3 bowlers
# 4. At least 1 all-rounder

constraints_matrix = np.array([
    np.ones(len(players)),
    (role_array == "Batter").astype(int),
    (role_array == "Bowler").astype(int),
    (role_array == "All-rounder").astype(int)
], dtype=float)

lower_bounds = np.array([
    SQUAD_SIZE,
    MIN_BATTERS,
    MIN_BOWLERS,
    MIN_ALL_ROUNDERS
], dtype=float)

upper_bounds = np.array([
    SQUAD_SIZE,
    np.inf,
    np.inf,
    np.inf
], dtype=float)

constraints = LinearConstraint(
    constraints_matrix,
    lower_bounds,
    upper_bounds
)

# Solve optimization problem.
solution = milp(
    c=objective,
    integrality=integrality,
    bounds=bounds,
    constraints=constraints,
    options={"disp": False}
)

if not solution.success:
    raise RuntimeError(
        f"Optimization failed: {solution.message}"
    )

print("\nOPTIMIZATION STATUS: Optimal")
print("Solver: SciPy MILP")


# --------------------------------------------------
# EXTRACT SELECTED PLAYERS
# --------------------------------------------------

selected_mask = solution.x > 0.5

result = players.loc[selected_mask].copy()

result = result.sort_values(
    "selection_score",
    ascending=False
).reset_index(drop=True)

result.insert(
    0,
    "selection_number",
    range(1, len(result) + 1)
)


# --------------------------------------------------
# VALIDATE SELECTED XI
# --------------------------------------------------

assert len(result) == 11, "Selected team must contain exactly 11 players."

assert (result["role"] == "Batter").sum() >= MIN_BATTERS
assert (result["role"] == "Bowler").sum() >= MIN_BOWLERS
assert (result["role"] == "All-rounder").sum() >= MIN_ALL_ROUNDERS


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

output_columns = [
    "selection_number",
    "player",
    "role",
    "runs",
    "strike_rate",
    "wickets",
    "economy",
    "batting_score",
    "bowling_score",
    "selection_score"
]

result[output_columns].to_csv(
    RESULT_DIR / "optimal_playing_xi.csv",
    index=False
)

players.sort_values(
    "selection_score",
    ascending=False
).to_csv(
    RESULT_DIR / "player_selection_scores.csv",
    index=False
)


# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

print("\n" + "=" * 55)
print("OPTIMAL IPL PLAYING XI")
print("=" * 55)

print(result[output_columns].to_string(index=False))

print("\nSELECTED ROLE DISTRIBUTION:")
print(result["role"].value_counts().to_string())

print(
    "\nTOTAL PERFORMANCE SCORE:",
    round(result["selection_score"].sum(), 2)
)

print("\nVALIDATION: ALL CONSTRAINTS PASSED")

print("\nSaved:")
print(RESULT_DIR / "optimal_playing_xi.csv")
print(RESULT_DIR / "player_selection_scores.csv")

print("\nPLAYING XI OPTIMIZATION COMPLETED.")

