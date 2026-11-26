
"""
IPL Match Win Prediction
ANOVA Feature Analysis

Purpose:
Identify which numerical pre-match features are statistically
associated with the match outcome (team1_won).
"""

from pathlib import Path
import warnings

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_selection import f_classif

warnings.filterwarnings("ignore", category=RuntimeWarning)

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "data" / "processed" / "match_features.csv"
RESULTS_DIR = ROOT / "results"
PROCESSED_DIR = ROOT / "data" / "processed"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("\nLoading match feature dataset...")

if not DATA_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_FILE}"
    )

df = pd.read_csv(DATA_FILE)

print(f"Dataset shape: {df.shape}")

TARGET = "team1_won"

if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' not found.")

# --------------------------------------------------
# 3. SELECT NUMERICAL PRE-MATCH FEATURES
# --------------------------------------------------

candidate_features = [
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
]

features = [
    column
    for column in candidate_features
    if column in df.columns
]

if not features:
    raise ValueError(
        "None of the expected numerical features were found."
    )

# Convert selected columns to numeric safely.
X = df[features].apply(
    pd.to_numeric, errors="coerce"
)

y = pd.to_numeric(df[TARGET], errors="coerce")

# Remove rows with missing values or infinite values.
valid = y.notna() & X.notna().all(axis=1)

valid &= X.apply(
    lambda column: column.map(
        lambda value: abs(value) != float("inf")
    )
).all(axis=1)

X = X.loc[valid].copy()
y = y.loc[valid].astype(int)

# Remove constant features because ANOVA cannot evaluate them.
usable_features = [
    column
    for column in X.columns
    if X[column].nunique() > 1
]

X = X[usable_features]

if len(usable_features) == 0:
    raise ValueError("No usable numerical features remain.")

if y.nunique() != 2:
    raise ValueError(
        "ANOVA analysis expects both target classes (0 and 1)."
    )

print(f"Valid records: {len(X)}")
print(f"Numerical features selected: {len(usable_features)}")

# --------------------------------------------------
# 4. PERFORM ANOVA F-TEST
# --------------------------------------------------

print("\nPerforming ANOVA F-test...")

f_scores, p_values = f_classif(X, y)

anova_results = pd.DataFrame({
    "feature": usable_features,
    "f_score": f_scores,
    "p_value": p_values,
})

anova_results = anova_results.dropna(
    subset=["f_score", "p_value"]
)

anova_results["significant_at_0.05"] = (
    anova_results["p_value"] < 0.05
)

anova_results = anova_results.sort_values(
    by="f_score",
    ascending=False
).reset_index(drop=True)

anova_results.insert(
    0,
    "rank",
    range(1, len(anova_results) + 1)
)

# --------------------------------------------------
# 5. SAVE RESULTS
# --------------------------------------------------

csv_output = PROCESSED_DIR / "anova_feature_scores.csv"

anova_results.to_csv(
    csv_output,
    index=False
)

print(f"\nFeature scores saved: {csv_output}")

# --------------------------------------------------
# 6. CREATE TOP FEATURES PLOT
# --------------------------------------------------

top_features = anova_results.head(10).sort_values(
    by="f_score",
    ascending=True
)

plt.figure(figsize=(10, 6))

plt.barh(
    top_features["feature"],
    top_features["f_score"]
)

plt.xlabel("ANOVA F-score")
plt.ylabel("Match features")
plt.title("Top 10 IPL Match Features - ANOVA Analysis")

plt.tight_layout()

plot_output = RESULTS_DIR / "anova_top_features.png"

plt.savefig(
    plot_output,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"Feature plot saved: {plot_output}")

# --------------------------------------------------
# 7. GENERATE REPORT
# --------------------------------------------------

report_output = RESULTS_DIR / "anova_report.txt"

with open(report_output, "w", encoding="utf-8") as report:

    report.write("IPL MATCH WIN PREDICTION PROJECT\n")
    report.write("ANOVA FEATURE ANALYSIS REPORT\n")
    report.write("=" * 55 + "\n\n")

    report.write(f"Total dataset records: {len(df)}\n")
    report.write(f"Valid records analyzed: {len(X)}\n")
    report.write(f"Target variable: {TARGET}\n")
    report.write(f"Features analyzed: {len(usable_features)}\n\n")

    report.write("TARGET DISTRIBUTION\n")
    report.write("-" * 55 + "\n")

    for label, count in y.value_counts().sort_index().items():
        report.write(
            f"Class {label}: {count} matches\n"
        )

    report.write("\nANOVA FEATURE RANKING\n")
    report.write("-" * 55 + "\n")

    report.write(
        anova_results.to_string(index=False)
    )

    report.write("\n\nINTERPRETATION\n")
    report.write("-" * 55 + "\n")

    report.write(
        "The ANOVA F-test compares the numerical feature "
        "distributions between the two match outcome classes.\n\n"
    )

    report.write(
        "A larger F-score indicates greater separation between "
        "the class means relative to within-class variation.\n"
    )

    report.write(
        "A p-value below 0.05 indicates statistical evidence "
        "of a difference between the two classes for that feature.\n\n"
    )

    report.write(
        "These results show association, not causation. "
        "Correlated features and multiple statistical tests "
        "should be considered when interpreting the rankings.\n"
    )

    report.write(
        "ANOVA results are exploratory and will be used to "
        "support feature selection for the prediction models.\n"
    )

print(f"Report saved: {report_output}")

# --------------------------------------------------
# 8. DISPLAY SUMMARY
# --------------------------------------------------

print("\n" + "=" * 60)
print("ANOVA ANALYSIS COMPLETED")
print("=" * 60)

print("\nTop 10 Important Features:\n")

print(
    anova_results.head(10).to_string(index=False)
)

print("\nGenerated files:")
print("1. data/processed/anova_feature_scores.csv")
print("2. results/anova_top_features.png")
print("3. results/anova_report.txt")

print("\nANOVA phase completed successfully!")
