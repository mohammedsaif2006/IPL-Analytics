
from datetime import date
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.prediction import prediction_engine as engine


# -------------------------------------------------
# LOAD MODEL AND HISTORICAL DATA
# -------------------------------------------------

hybrid, metadata = engine.load_model()

matches = pd.read_csv(engine.DATA_FILE)

matches["date"] = pd.to_datetime(matches["date"], errors="coerce")

matches = matches.dropna(
    subset=["date", "team1", "team2", "winner"]
).copy()

for column in ["team1", "team2", "winner"]:
    matches[column] = matches[column].apply(engine.normalize_team)

matches["venue"] = (
    matches["venue"].fillna("Unknown").astype(str).str.strip()
)

matches = matches[
    matches["winner"].isin(matches["team1"])
    | matches["winner"].isin(matches["team2"])
].copy()

matches = matches.sort_values("date").reset_index(drop=True)

AVAILABLE_TEAMS = sorted(set(matches["team1"]) | set(matches["team2"]))
AVAILABLE_VENUES = sorted(matches["venue"].unique().tolist())
LATEST_MATCH_DATE = matches["date"].max()

XI_FILE = engine.PLAYING_XI_FILE


# -------------------------------------------------
# FASTAPI APPLICATION
# -------------------------------------------------

app = FastAPI(
    title="IPL Analytics API",
    description="IPL analytics and hybrid Decision Tree + KNN prediction.",
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -------------------------------------------------
# REQUEST SCHEMA
# -------------------------------------------------

class PredictionRequest(BaseModel):
    team1: str = Field(min_length=2)
    team2: str = Field(min_length=2)
    venue: str = Field(min_length=2)
    match_date: date


# -------------------------------------------------
# EXISTING ENDPOINTS
# -------------------------------------------------

@app.get("/api/health")
def health():
    return {
        "status": "healthy",
        "model": "Decision Tree + KNN Hybrid",
        "voting": hybrid["voting"],
        "tree_weight": hybrid["tree_weight"],
        "knn_weight": hybrid["knn_weight"],
        "feature_count": len(metadata["features"]),
        "historical_matches": len(matches),
        "latest_historical_match": str(LATEST_MATCH_DATE.date()),
    }


@app.get("/api/teams")
def get_teams():
    return {
        "teams": AVAILABLE_TEAMS,
        "venues": AVAILABLE_VENUES,
        "team_count": len(AVAILABLE_TEAMS),
        "venue_count": len(AVAILABLE_VENUES),
    }


@app.post("/api/predict")
def predict(request: PredictionRequest):
    team1 = engine.normalize_team(request.team1)
    team2 = engine.normalize_team(request.team2)
    venue = request.venue.strip()

    if team1 == team2:
        raise HTTPException(400, "Please select two different teams.")

    if team1 not in AVAILABLE_TEAMS or team2 not in AVAILABLE_TEAMS:
        raise HTTPException(400, "Unknown team selected.")

    if venue not in AVAILABLE_VENUES:
        raise HTTPException(400, f"Unknown venue: {venue}")

    prediction_date = pd.Timestamp(request.match_date)

    if prediction_date <= LATEST_MATCH_DATE:
        raise HTTPException(
            400,
            "Match date must be later than the latest historical match "
            f"({LATEST_MATCH_DATE.date()}).",
        )

    try:
        result = engine.predict_match(
            hybrid, metadata, matches, team1, team2, venue, prediction_date
        )
    except (ValueError, KeyError) as error:
        raise HTTPException(400, str(error))

    return {
        "team1": result["team1"],
        "team2": result["team2"],
        "venue": result["venue"],
        "date": result["date"],
        "predicted_winner": result["predicted_winner"],
        "team1_probability": float(result["team1_probability"]),
        "team2_probability": float(result["team2_probability"]),
        "decision_tree_probability": float(result["tree_probability"]),
        "knn_probability": float(result["knn_probability"]),
        "hybrid_probability": float(result["hybrid_probability"]),
        "threshold": float(result["threshold"]),
        "model": "Decision Tree + KNN Hybrid",
        "tree_weight": hybrid["tree_weight"],
        "knn_weight": hybrid["knn_weight"],
    }


# -------------------------------------------------
# TEAM ANALYSIS
# -------------------------------------------------

@app.get("/api/team-analysis")
def team_analysis(team: str | None = None, opponent: str | None = None):
    selected_team = engine.normalize_team(team) if team else None
    selected_opponent = engine.normalize_team(opponent) if opponent else None

    if selected_team and selected_team not in AVAILABLE_TEAMS:
        raise HTTPException(404, "Team not found.")

    if selected_opponent and selected_opponent not in AVAILABLE_TEAMS:
        raise HTTPException(404, "Opponent not found.")

    def team_record(name):
        played = matches[
            (matches["team1"] == name) | (matches["team2"] == name)
        ]
        wins = int((played["winner"] == name).sum())
        total = len(played)
        losses = int(((played["winner"] != name)).sum())

        recent = played.tail(5)
        recent_form = [
            "W" if winner == name else "L"
            for winner in recent["winner"].tolist()
        ]

        return {
            "team": name,
            "matches": total,
            "wins": wins,
            "losses": losses,
            "win_percentage": round(wins / total * 100, 2) if total else 0,
            "recent_form": recent_form,
        }

    if selected_team:
        response = team_record(selected_team)

        if selected_opponent:
            h2h = matches[
                (
                    (matches["team1"] == selected_team)
                    & (matches["team2"] == selected_opponent)
                )
                | (
                    (matches["team1"] == selected_opponent)
                    & (matches["team2"] == selected_team)
                )
            ]
            response["head_to_head"] = {
                "opponent": selected_opponent,
                "matches": len(h2h),
                "team_wins": int((h2h["winner"] == selected_team).sum()),
                "opponent_wins": int((h2h["winner"] == selected_opponent).sum()),
            }

        return response

    return {
        "teams": [team_record(name) for name in AVAILABLE_TEAMS]
    }


# -------------------------------------------------
# OPTIMIZED PLAYING XI
# -------------------------------------------------

@app.get("/api/team-selection")
def team_selection():
    if not XI_FILE.exists():
        raise HTTPException(404, "Optimized Playing XI file not found.")

    players = pd.read_csv(XI_FILE).fillna(0)

    return {
        "title": "Optimized IPL Playing XI",
        "source": "results/optimization/optimal_playing_xi.csv",
        "selection_count": len(players),
        "selection_type": "Global optimized XI from the existing project output",
        "players": players.to_dict(orient="records"),
        "role_summary": (
            players["role"].value_counts().to_dict()
            if "role" in players.columns else {}
        ),
    }


# -------------------------------------------------
# IPL STATISTICS
# -------------------------------------------------

@app.get("/api/statistics")
def statistics():
    team_wins = (
        matches["winner"].value_counts()
        .rename_axis("team")
        .reset_index(name="wins")
    )

    season_wins = (
        matches.groupby(["season", "winner"])
        .size()
        .reset_index(name="wins")
        .sort_values(["season", "wins"], ascending=[True, False])
    )

    top_players = (
        matches["player_of_match"]
        .dropna()
        .value_counts()
        .head(10)
        .rename_axis("player")
        .reset_index(name="awards")
    )

    venue_counts = (
        matches["venue"].value_counts()
        .head(10)
        .rename_axis("venue")
        .reset_index(name="matches")
    )

    return {
        "total_matches": len(matches),
        "total_teams": len(AVAILABLE_TEAMS),
        "total_venues": len(AVAILABLE_VENUES),
        "seasons": sorted(matches["season"].dropna().astype(str).unique().tolist()),
        "team_wins": team_wins.to_dict(orient="records"),
        "season_wins": season_wins.to_dict(orient="records"),
        "top_players": top_players.to_dict(orient="records"),
        "venue_counts": venue_counts.to_dict(orient="records"),
    }


# -------------------------------------------------
# MATCH HISTORY
# -------------------------------------------------

@app.get("/api/match-history")
def match_history(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    team: str | None = None,
    season: str | None = None,
):
    data = matches.copy()

    if team:
        selected = engine.normalize_team(team)
        data = data[
            (data["team1"] == selected) | (data["team2"] == selected)
        ]

    if season:
        data = data[data["season"].astype(str) == str(season)]

    total = len(data)
    data = data.sort_values("date", ascending=False).iloc[offset:offset + limit]

    columns = [
        "id", "season", "date", "team1", "team2",
        "winner", "venue", "player_of_match", "result",
        "result_margin",
    ]

    records = data[columns].copy()
    records["date"] = records["date"].dt.strftime("%Y-%m-%d")
    records = records.astype(object).where(pd.notna(records), None)

    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "matches": records.to_dict(orient="records"),
    }
