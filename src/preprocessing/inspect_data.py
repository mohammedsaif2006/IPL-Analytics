
import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "data" / "raw"
RESULT_DIR = BASE_DIR / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

matches_path = RAW_DIR / "matches.csv"
deliveries_path = RAW_DIR / "deliveries.csv"


def inspect_dataset(df, name):
    print("\n" + "=" * 65)
    print(f"DATASET: {name}")
    print("=" * 65)

    print("\nShape:")
    print(f"Rows: {df.shape[0]:,}")
    print(f"Columns: {df.shape[1]}")

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes.to_string())

    print("\nMissing values (top 15):")
    print(
        df.isnull().sum()
        .sort_values(ascending=False)
        .head(15)
        .to_string()
    )

    print("\nDuplicate rows:")
    print(df.duplicated().sum())

    print("\nFirst five records:")
    print(df.head().to_string())


def main():
    if not matches_path.exists():
        raise FileNotFoundError(f"Missing file: {matches_path}")

    if not deliveries_path.exists():
        raise FileNotFoundError(f"Missing file: {deliveries_path}")

    print("Loading IPL datasets...")

    matches = pd.read_csv(matches_path)
    deliveries = pd.read_csv(deliveries_path)

    inspect_dataset(matches, "MATCHES")
    inspect_dataset(deliveries, "DELIVERIES")

    print("\n" + "=" * 65)
    print("IPL DATASET VALIDATION")
    print("=" * 65)

    print("\nMatch seasons:")
    print(matches["season"].value_counts().sort_index())

    print("\nDate range:")
    dates = pd.to_datetime(matches["date"], errors="coerce")
    print("Start:", dates.min())
    print("End:", dates.max())

    print("\nNumber of unique matches:")
    print("Matches file:", matches["id"].nunique())
    print("Deliveries file:", deliveries["match_id"].nunique())

    print("\nUnique teams:")
    teams = sorted(set(matches["team1"].dropna()) |
                   set(matches["team2"].dropna()))
    print(teams)

    print("\nUnique batters:", deliveries["batter"].nunique())
    print("Unique bowlers:", deliveries["bowler"].nunique())

    match_ids = set(matches["id"])
    delivery_ids = set(deliveries["match_id"])

    print("\nJoin validation:")
    print("Delivery match IDs missing from matches:",
          len(delivery_ids - match_ids))
    print("Matches without deliveries:",
          len(match_ids - delivery_ids))

    print("\nMatch winner missing values:")
    print(matches["winner"].isna().sum())

    print("\nSaving audit report...")

    report = RESULT_DIR / "dataset_audit.txt"

    with open(report, "w", encoding="utf-8") as file:
        file.write("IPL DATASET AUDIT\n\n")
        file.write(f"Matches shape: {matches.shape}\n")
        file.write(f"Deliveries shape: {deliveries.shape}\n\n")

        file.write("MATCHES COLUMNS\n")
        file.write(str(matches.dtypes) + "\n\n")

        file.write("DELIVERIES COLUMNS\n")
        file.write(str(deliveries.dtypes) + "\n\n")

        file.write("MATCHES MISSING VALUES\n")
        file.write(str(matches.isnull().sum()) + "\n\n")

        file.write("DELIVERIES MISSING VALUES\n")
        file.write(str(deliveries.isnull().sum()) + "\n\n")

        file.write(f"Match duplicates: {matches.duplicated().sum()}\n")
        file.write(
            f"Delivery duplicates: {deliveries.duplicated().sum()}\n"
        )

        file.write(f"\nSeasons:\n{matches['season'].value_counts()}\n")

    print(f"\nAudit saved to: {report}")
    print("\nDATA INSPECTION COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
