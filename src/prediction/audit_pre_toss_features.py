
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

METADATA_PATH = (
    ROOT / "models" / "pre_toss_hybrid"
    / "pre_toss_hybrid_metadata.json"
)
DATA_PATH = (
    ROOT / "data" / "processed"
    / "match_features_engineered.csv"
)
OUTPUT_DIR = ROOT / "results" / "pre_toss_hybrid"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Source-code review findings:
# 1. Historical team statistics use stored previous match results.
# 2. Recent form uses previous match records.
# 3. H2H and venue statistics use previously accumulated history.
# 4. Historical updates are applied after all matches on a date
#    have had their features calculated.
# 5. Elo ratings are recorded before the current date's updates.
# 6. Derived features are arithmetic combinations of these inputs.

FEATURE_RULES = {
    "team1_matches_before": "Historical team match count",
    "team2_matches_before": "Historical team match count",
    "team1_wins_before": "Historical team wins",
    "team2_wins_before": "Historical team wins",
    "team1_win_rate": "Historical team win rate",
    "team2_win_rate": "Historical team win rate",
    "team1_recent_wins": "Previous-match recent form",
    "team2_recent_wins": "Previous-match recent form",
    "team1_recent_win_rate": "Previous-match recent form",
    "team2_recent_win_rate": "Previous-match recent form",
    "h2h_matches_before": "Previous head-to-head matches",
    "team1_h2h_wins": "Previous head-to-head wins",
    "team2_h2h_wins": "Previous head-to-head wins",
    "team1_h2h_win_rate": "Previous head-to-head win rate",
    "team2_h2h_win_rate": "Previous head-to-head win rate",
    "team1_venue_matches": "Previous venue experience",
    "team2_venue_matches": "Previous venue experience",
    "team1_venue_win_rate": "Previous venue win rate",
    "team2_venue_win_rate": "Previous venue win rate",
    "team1_elo_before": "Pre-match Elo rating",
    "team2_elo_before": "Pre-match Elo rating",
    "elo_difference": "Difference between pre-match Elo ratings",
    "team1_elo_expected_win_probability": "Probability from pre-match Elo",
    "historical_win_rate_difference": "Difference of historical win rates",
    "historical_wins_difference": "Difference of historical win counts",
    "matches_played_difference": "Difference of previous match counts",
    "recent_form_difference": "Difference of previous recent form",
    "recent_wins_difference": "Difference of previous recent wins",
    "h2h_win_rate_difference": "Difference of previous H2H rates",
    "h2h_wins_difference": "Difference of previous H2H wins",
    "venue_win_rate_difference": "Difference of previous venue rates",
    "venue_experience_difference": "Difference of previous venue experience",
    "average_team_elo": "Average of pre-match Elo ratings",
}

# Load metadata and dataset
with open(METADATA_PATH, "r", encoding="utf-8") as file:
    metadata = json.load(file)

df = pd.read_csv(DATA_PATH)

features = metadata["features"]

print("=" * 75)
print("FINAL PRE-TOSS FEATURE AVAILABILITY AUDIT")
print("=" * 75)

print(f"\nDataset rows: {len(df)}")
print(f"Model features: {len(features)}")

rows = []

for feature in features:
    exists = feature in df.columns
    has_rule = feature in FEATURE_RULES

    if not exists:
        status = "Not approved - missing from dataset"
        basis = "Feature column does not exist."
    elif not has_rule:
        status = "Requires investigation"
        basis = "No source-code review rule exists."
    else:
        status = "Approved"
        basis = FEATURE_RULES[feature]

    rows.append({
        "feature": feature,
        "exists_in_dataset": exists,
        "final_classification": status,
        "verification_basis": basis
    })

audit_df = pd.DataFrame(rows)

# Verify target columns are not model inputs
target_columns = ["team1_won", "winner"]
target_leakage = [
    column for column in target_columns if column in features
]

# Verify toss-related fields are not model inputs
toss_features = [
    feature for feature in features
    if "toss" in feature.lower()
]

# Check metadata feature count
metadata_count = metadata.get("feature_count")
feature_count_matches = (
    metadata_count == len(features)
)

approved_count = int(
    (audit_df["final_classification"] == "Approved").sum()
)
not_approved_count = len(features) - approved_count

# Final audit result
audit_passed = (
    len(features) == 33
    and approved_count == 33
    and not_approved_count == 0
    and not target_leakage
    and not toss_features
    and feature_count_matches
)

print("\nFEATURE AUDIT:")
print(audit_df.to_string(index=False))

print("\n" + "=" * 75)
print("ADDITIONAL VALIDATION")
print("=" * 75)

print(f"Approved features: {approved_count}")
print(f"Features needing investigation: {not_approved_count}")
print(f"Target leakage detected: {bool(target_leakage)}")
print(f"Toss features detected: {bool(toss_features)}")
print(f"Metadata feature count matches: {feature_count_matches}")

# Save detailed CSV
audit_path = (
    OUTPUT_DIR / "pre_toss_feature_availability_audit.csv"
)
audit_df.to_csv(audit_path, index=False)

# Save detailed summary
summary = {
    "audit_name": "Final Pre-Toss Feature Availability Audit",
    "total_features": len(features),
    "approved_features": approved_count,
    "features_needing_investigation": not_approved_count,
    "dataset_rows": len(df),
    "metadata_feature_count": metadata_count,
    "metadata_feature_count_matches": feature_count_matches,
    "target_columns_checked": target_columns,
    "target_leakage_features": target_leakage,
    "toss_features": toss_features,
    "audit_passed": audit_passed,
    "source_code_review": {
        "historical_statistics": (
            "Historical team, recent-form, H2H and venue "
            "statistics use previously accumulated match history."
        ),
        "same_day_protection": (
            "Historical updates are applied after features "
            "for all matches on the date are calculated."
        ),
        "elo": (
            "Elo ratings are recorded before daily rating "
            "updates are applied."
        ),
        "derived_features": (
            "Derived features are arithmetic combinations "
            "of historical statistics and pre-match Elo."
        )
    },
    "limitations": [
        "Approval is based on inspection of the feature-generation "
        "source code and the existing pipeline validation.",
        "The audit does not guarantee that future live inputs "
        "will be supplied correctly.",
        "Venue and team information must be known before prediction.",
        "Elo starts at 1500 and has no explicit off-season regression.",
        "The audit does not establish model predictive accuracy."
    ],
    "important_note": (
        "The inspected feature-generation logic supports pre-toss "
        "availability and prevents current-date match results from "
        "affecting that date's historical and Elo features."
    )
}

summary_path = (
    OUTPUT_DIR / "pre_toss_feature_audit_summary.json"
)

with open(summary_path, "w", encoding="utf-8") as file:
    json.dump(summary, file, indent=4)

print("\n" + "=" * 75)
print("AUDIT FILES SAVED")
print("=" * 75)

print(f"CSV: {audit_path}")
print(f"Summary: {summary_path}")

print("\nFINAL RESULT:")
print("PASS" if audit_passed else "CHECK REQUIRED")

if not audit_passed:
    print("\nReview the feature classifications and validation details.")
else:
    print("All 33 model features passed the reviewed audit checks.")
