
import pandas as pd
from pathlib import Path

# ============================================================
# IPL MATCH WIN PROBABILITY & TEAM SELECTION
# DATA PREPROCESSING AND VALIDATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"

MATCHES_PATH = RAW_DIR / "matches.csv"
DELIVERIES_PATH = RAW_DIR / "deliveries.csv"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# 1. CLEAN TEXT COLUMNS
# ------------------------------------------------------------

def clean_text_columns(df):

    for col in df.select_dtypes(include=["object", "str"]).columns:

        df[col] = df[col].map(
            lambda value: value.strip()
            if isinstance(value, str)
            else value
        )

    return df


# ------------------------------------------------------------
# 2. MAIN PREPROCESSING FUNCTION
# ------------------------------------------------------------

def main():

    print("=" * 65)
    print("IPL DATA PREPROCESSING STARTED")
    print("=" * 65)

    # --------------------------------------------------------
    # STEP 1: CHECK INPUT FILES
    # --------------------------------------------------------

    if not MATCHES_PATH.exists():
        raise FileNotFoundError(
            f"Matches dataset not found: {MATCHES_PATH}"
        )

    if not DELIVERIES_PATH.exists():
        raise FileNotFoundError(
            f"Deliveries dataset not found: {DELIVERIES_PATH}"
        )

    # --------------------------------------------------------
    # STEP 2: LOAD DATASETS
    # --------------------------------------------------------

    print("\nLoading datasets...")

    matches = pd.read_csv(MATCHES_PATH)
    deliveries = pd.read_csv(DELIVERIES_PATH)

    original_match_count = len(matches)
    original_delivery_count = len(deliveries)

    print("Matches loaded:", original_match_count)
    print("Deliveries loaded:", original_delivery_count)

    # --------------------------------------------------------
    # STEP 3: CLEAN TEXT
    # --------------------------------------------------------

    print("\nCleaning text columns...")

    matches = clean_text_columns(matches)
    deliveries = clean_text_columns(deliveries)

    # --------------------------------------------------------
    # STEP 4: CONVERT DATE COLUMN
    # --------------------------------------------------------

    print("Converting match dates...")

    matches["date"] = pd.to_datetime(
        matches["date"],
        errors="coerce"
    )

    # --------------------------------------------------------
    # STEP 5: CONVERT NUMERIC COLUMNS
    # --------------------------------------------------------

    print("Converting numeric columns...")

    match_numeric_columns = [
        "id",
        "result_margin",
        "target_runs",
        "target_overs"
    ]

    delivery_numeric_columns = [
        "match_id",
        "inning",
        "over",
        "ball",
        "batsman_runs",
        "extra_runs",
        "total_runs",
        "is_wicket"
    ]

    for col in match_numeric_columns:

        matches[col] = pd.to_numeric(
            matches[col],
            errors="coerce"
        )

    for col in delivery_numeric_columns:

        deliveries[col] = pd.to_numeric(
            deliveries[col],
            errors="coerce"
        )

    # --------------------------------------------------------
    # STEP 6: CHECK DUPLICATES
    # --------------------------------------------------------

    print("\nChecking duplicate records...")

    duplicate_match_ids = matches["id"].duplicated().sum()

    duplicate_match_rows = matches.duplicated().sum()

    duplicate_delivery_rows = deliveries.duplicated().sum()

    # --------------------------------------------------------
    # STEP 7: VALIDATE MATCH IDS
    # --------------------------------------------------------

    print("Validating match and delivery relationships...")

    match_ids = set(matches["id"].dropna())

    delivery_match_ids = set(
        deliveries["match_id"].dropna()
    )

    orphan_delivery_ids = (
        delivery_match_ids - match_ids
    )

    matches_without_deliveries = (
        match_ids - delivery_match_ids
    )

    # --------------------------------------------------------
    # STEP 8: VALIDATE TEAM NAMES
    # --------------------------------------------------------

    print("Validating participating teams...")

    match_teams = matches.set_index("id")[
        ["team1", "team2"]
    ]

    delivery_teams = deliveries[
        ["match_id", "batting_team", "bowling_team"]
    ].merge(
        match_teams,
        left_on="match_id",
        right_index=True,
        how="left"
    )

    # CORRECTED TEAM VALIDATION
    # Compare each delivery's teams against its match teams.

    valid_batting_team = (
        (delivery_teams["batting_team"] == delivery_teams["team1"])
        |
        (delivery_teams["batting_team"] == delivery_teams["team2"])
    )

    valid_bowling_team = (
        (delivery_teams["bowling_team"] == delivery_teams["team1"])
        |
        (delivery_teams["bowling_team"] == delivery_teams["team2"])
    )

    invalid_batting_teams = (
        ~valid_batting_team
    ).sum()

    invalid_bowling_teams = (
        ~valid_bowling_team
    ).sum()

    # --------------------------------------------------------
    # STEP 9: VALIDATE MATCH WINNERS
    # --------------------------------------------------------

    print("Validating match winners...")

    missing_winners = matches["winner"].isna().sum()

    winner_not_participant = (
        matches["winner"].notna()
        &
        ~(
            (matches["winner"] == matches["team1"])
            |
            (matches["winner"] == matches["team2"])
        )
    ).sum()

    # --------------------------------------------------------
    # STEP 10: CHECK MISSING VALUES
    # --------------------------------------------------------

    print("Checking missing values...")

    matches_missing = matches.isna().sum()

    deliveries_missing = deliveries.isna().sum()

    # --------------------------------------------------------
    # STEP 11: SAVE PROCESSED DATASETS
    # --------------------------------------------------------

    print("\nSaving processed datasets...")

    matches_output = PROCESSED_DIR / "matches_clean.csv"

    deliveries_output = PROCESSED_DIR / "deliveries_clean.csv"

    matches.to_csv(
        matches_output,
        index=False,
        date_format="%Y-%m-%d"
    )

    deliveries.to_csv(
        deliveries_output,
        index=False
    )

    # --------------------------------------------------------
    # STEP 12: GENERATE VALIDATION REPORT
    # --------------------------------------------------------

    print("Generating preprocessing report...")

    report_path = RESULTS_DIR / "preprocessing_report.txt"

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as report:

        report.write(
            "IPL DATA PREPROCESSING AND VALIDATION REPORT\n"
        )

        report.write("=" * 65 + "\n\n")

        report.write("1. DATASET INFORMATION\n")
        report.write("-" * 40 + "\n")

        report.write(
            f"Original matches: {original_match_count}\n"
        )

        report.write(
            f"Original deliveries: {original_delivery_count}\n"
        )

        report.write(
            f"Processed matches: {len(matches)}\n"
        )

        report.write(
            f"Processed deliveries: {len(deliveries)}\n\n"
        )

        report.write("2. DUPLICATE VALIDATION\n")
        report.write("-" * 40 + "\n")

        report.write(
            f"Duplicate match IDs: {duplicate_match_ids}\n"
        )

        report.write(
            f"Duplicate match rows: {duplicate_match_rows}\n"
        )

        report.write(
            f"Duplicate delivery rows: {duplicate_delivery_rows}\n\n"
        )

        report.write("3. MATCH-DELIVERY RELATIONSHIP\n")
        report.write("-" * 40 + "\n")

        report.write(
            f"Orphan delivery match IDs: "
            f"{len(orphan_delivery_ids)}\n"
        )

        report.write(
            f"Matches without deliveries: "
            f"{len(matches_without_deliveries)}\n\n"
        )

        report.write("4. TEAM VALIDATION\n")
        report.write("-" * 40 + "\n")

        report.write(
            f"Invalid batting team rows: "
            f"{invalid_batting_teams}\n"
        )

        report.write(
            f"Invalid bowling team rows: "
            f"{invalid_bowling_teams}\n\n"
        )

        report.write("5. WINNER VALIDATION\n")
        report.write("-" * 40 + "\n")

        report.write(
            f"Missing winners: {missing_winners}\n"
        )

        report.write(
            f"Winners not listed as participants: "
            f"{winner_not_participant}\n\n"
        )

        report.write("6. MISSING VALUES - MATCHES\n")
        report.write("-" * 40 + "\n")

        report.write(
            matches_missing.to_string() + "\n\n"
        )

        report.write("7. MISSING VALUES - DELIVERIES\n")
        report.write("-" * 40 + "\n")

        report.write(
            deliveries_missing.to_string() + "\n\n"
        )

        report.write("8. IPL SEASON COUNTS\n")
        report.write("-" * 40 + "\n")

        report.write(
            matches["season"].value_counts().to_string()
        )

        report.write("\n\n")
        report.write(
            "Original raw datasets were not modified.\n"
        )

    # --------------------------------------------------------
    # STEP 13: DISPLAY FINAL RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("PREPROCESSING RESULTS")
    print("=" * 65)

    print("Original matches:", original_match_count)
    print("Original deliveries:", original_delivery_count)

    print("\nDuplicate match IDs:", duplicate_match_ids)
    print("Duplicate match rows:", duplicate_match_rows)
    print("Duplicate delivery rows:", duplicate_delivery_rows)

    print("\nOrphan delivery IDs:", len(orphan_delivery_ids))

    print(
        "Matches without deliveries:",
        len(matches_without_deliveries)
    )

    print(
        "Invalid batting team rows:",
        invalid_batting_teams
    )

    print(
        "Invalid bowling team rows:",
        invalid_bowling_teams
    )

    print("\nMissing winners:", missing_winners)

    print(
        "Winners not listed as participants:",
        winner_not_participant
    )

    print("\n" + "=" * 65)
    print("GENERATED FILES")
    print("=" * 65)

    print("\n1.", matches_output)
    print("2.", deliveries_output)
    print("3.", report_path)

    print("\nIPL PREPROCESSING SUCCESSFUL!")


# ------------------------------------------------------------
# PROGRAM ENTRY POINT
# ------------------------------------------------------------

if __name__ == "__main__":
    main()
