import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "data" / "processed" / "match_features_engineered.csv"
METADATA_FILE = ROOT / "models" / "pre_toss_hybrid" / "pre_toss_hybrid_metadata.json"

NORMALIZED_SOURCE = ROOT / "src" / "preprocessing" / "match_features_normalized.py"
ELO_SOURCE = ROOT / "src" / "preprocessing" / "elo_features.py"
ENGINEERING_SOURCE = ROOT / "src" / "preprocessing" / "feature_engineering.py"

OUTPUT_DIR = ROOT / "results" / "pre_toss_hybrid"
REPORT_FILE = OUTPUT_DIR / "pre_toss_pipeline_validation_report.txt"
DETAIL_FILE = OUTPUT_DIR / "pre_toss_pipeline_validation_details.json"


results = []


def record(name, passed, details):
    results.append({
        "check": name,
        "status": "PASS" if passed else "FAIL",
        "details": details
    })


def read_source(path):
    if not path.exists():
        raise FileNotFoundError(f"Source file not found: {path}")
    return path.read_text(encoding="utf-8", errors="replace")


def position_after(text, first, second):
    """True if second appears after first."""
    a = text.find(first)
    b = text.find(second)
    return a >= 0 and b > a


def main():
    print("=" * 68)
    print("PRE-TOSS PIPELINE VALIDATION")
    print("=" * 68)

    # ---------------------------------------------------------
    # 1. Load dataset and model metadata
    # ---------------------------------------------------------
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    if not METADATA_FILE.exists():
        raise FileNotFoundError(f"Metadata not found: {METADATA_FILE}")

    df = pd.read_csv(DATA_FILE)
    metadata = json.loads(METADATA_FILE.read_text(encoding="utf-8"))

    features = metadata.get("features", [])
    feature_count = metadata.get("feature_count")

    record(
        "Dataset loaded",
        not df.empty,
        f"Rows: {len(df)}, columns: {len(df.columns)}"
    )

    record(
        "Metadata feature list exists",
        isinstance(features, list) and len(features) > 0,
        f"Features listed: {len(features) if isinstance(features, list) else 0}"
    )

    record(
        "Metadata feature count matches list",
        feature_count == len(features),
        f"Metadata count: {feature_count}; actual list length: {len(features)}"
    )

    # ---------------------------------------------------------
    # 2. Verify model features exist in the dataset
    # ---------------------------------------------------------
    missing_features = [col for col in features if col not in df.columns]

    record(
        "All model features exist in dataset",
        len(missing_features) == 0,
        f"Missing features: {missing_features if missing_features else 'None'}"
    )

    # ---------------------------------------------------------
    # 3. Check for toss/result leakage in pre-toss feature list
    # ---------------------------------------------------------
    forbidden_patterns = [
        r"toss",
        r"winner",
        r"isfraud",
        r"target",
        r"result",
        r"win_label",
        r"team1_won",
    ]

    suspicious_features = [
        feature for feature in features
        if any(re.search(pattern, feature, flags=re.IGNORECASE)
               for pattern in forbidden_patterns)
    ]

    record(
        "Pre-toss feature list excludes toss/result fields",
        len(suspicious_features) == 0,
        f"Suspicious feature names: {suspicious_features if suspicious_features else 'None'}"
    )

    # ---------------------------------------------------------
    # 4. Verify target is not included in model features
    # ---------------------------------------------------------
    target_candidates = [
        "team1_won", "winner", "result", "target", "is_winner"
    ]

    target_columns_present = [
        col for col in target_candidates if col in df.columns
    ]

    target_in_features = [
        col for col in features if col in target_columns_present
    ]

    record(
        "Target columns excluded from model inputs",
        len(target_in_features) == 0,
        f"Target columns found in dataset: {target_columns_present}; "
        f"target columns used as features: {target_in_features}"
    )

    # ---------------------------------------------------------
    # 5. Check historical feature update ordering
    # ---------------------------------------------------------
    history_text = read_source(NORMALIZED_SOURCE)

    history_groups_by_date = bool(re.search(
        r'groupby\s*\(\s*["\']date["\']',
        history_text
    ))

    history_has_daily_updates = "daily_updates" in history_text

    history_updates_after_feature_loop = (
        position_after(
            history_text,
            "daily_updates",
            "for update in daily_updates"
        )
    )

    history_check = (
        history_groups_by_date
        and history_has_daily_updates
        and history_updates_after_feature_loop
    )
    history_check = (
        history_groups_by_date
        and history_has_daily_updates
        and history_updates_after_feature_loop
    )

    record(
        "Historical features use date-batched updates",
        history_check,
        "Date grouping found: "
        f"{history_groups_by_date}; daily update queue found: "
        f"{history_has_daily_updates}; update loop follows queue creation: "
        f"{history_updates_after_feature_loop}. "
        "This is a source-structure check, not a complete runtime proof."
    )

    # ---------------------------------------------------------
    # 6. Check Elo update ordering
    # ---------------------------------------------------------
    elo_text = read_source(ELO_SOURCE)

    elo_groups_by_date = bool(re.search(
        r'groupby\s*\(\s*["\']match_date["\']',
        elo_text
    ))

    elo_has_daily_deltas = "daily_deltas" in elo_text

    elo_updates_after_daily_calculation = (
        position_after(
            elo_text,
            "daily_deltas",
            "for team, delta in daily_deltas.items()"
        )
    )

    elo_check = (
        elo_groups_by_date
        and elo_has_daily_deltas
        and elo_updates_after_daily_calculation
    )

    record(
        "Elo uses date-batched rating updates",
        elo_check,
        "Date grouping found: "
        f"{elo_groups_by_date}; daily delta queue found: "
        f"{elo_has_daily_deltas}; rating update follows delta creation: "
        f"{elo_updates_after_daily_calculation}. "
        "This is a source-structure check, not a complete runtime proof."
    )

    # ---------------------------------------------------------
    # 7. Check engineered Elo difference consistency
    # ---------------------------------------------------------
    elo_columns = {
        "team1_elo_before",
        "team2_elo_before",
        "elo_difference"
    }

    if elo_columns.issubset(df.columns):
        calculated_difference = (
            df["team1_elo_before"] - df["team2_elo_before"]
        )
        max_error = (
            calculated_difference - df["elo_difference"]
        ).abs().max()

        elo_consistent = bool(max_error < 1e-6)
        elo_details = f"Maximum Elo difference error: {max_error}"
    else:
        elo_consistent = False
        missing = sorted(elo_columns - set(df.columns))
        elo_details = f"Required Elo columns missing: {missing}"

    record(
        "Elo difference values are consistent",
        elo_consistent,
        elo_details
    )

    # ---------------------------------------------------------
    # 8. Check missing values in model input features
    # ---------------------------------------------------------
    if features and all(col in df.columns for col in features):
        missing_values = int(df[features].isna().sum().sum())
        missing_check = missing_values == 0
        missing_details = f"Missing values across model features: {missing_values}"
    else:
        missing_check = False
        missing_details = "Could not check because one or more model features are missing."

    record(
        "Model feature columns have no missing values",
        missing_check,
        missing_details
    )

    # ---------------------------------------------------------
    # 9. Check metadata indicates pre-toss feature count
    # ---------------------------------------------------------
    record(
        "Pre-toss feature count is 33",
        len(features) == 33,
        f"Feature count found: {len(features)}"
    )

    # ---------------------------------------------------------
    # 10. Save reports
    # ---------------------------------------------------------
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    passed = sum(item["status"] == "PASS" for item in results)
    failed = sum(item["status"] == "FAIL" for item in results)

    report_lines = [
        "PRE-TOSS PIPELINE VALIDATION REPORT",
        "=" * 55,
        f"Dataset: {DATA_FILE}",
        f"Metadata: {METADATA_FILE}",
        f"Dataset rows: {len(df)}",
        f"Dataset columns: {len(df.columns)}",
        f"Pre-toss model features: {len(features)}",
        "",
        f"Checks passed: {passed}",
        f"Checks failed: {failed}",
        "",
        "INDIVIDUAL CHECK RESULTS",
        "-" * 55,
    ]

    for item in results:
        report_lines.extend([
            f"[{item['status']}] {item['check']}",
            f"    {item['details']}",
            ""
        ])

    report_lines.extend([
        "IMPORTANT LIMITATION",
        "-" * 55,
        "This automated report checks dataset consistency and selected source-code "
        "structures. Static source checks do not mathematically prove the absence "
        "of all leakage. The pre-toss feature audit is an initial availability "
        "check and still requires confirmation that every feature is computed "
        "only from information available before the toss.",
    ])

    REPORT_FILE.write_text("\n".join(report_lines), encoding="utf-8")

    summary = {
        "dataset": str(DATA_FILE),
        "metadata": str(METADATA_FILE),
        "dataset_rows": int(len(df)),
        "dataset_columns": int(len(df.columns)),
        "feature_count": int(len(features)),
        "passed": passed,
        "failed": failed,
        "results": results,
        "limitation": (
            "Static source checks and consistency checks are not a mathematical "
            "proof of absence of all leakage."
        )
    }

    DETAIL_FILE.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8"
    )

    print("\nVALIDATION RESULTS")
    print("-" * 68)

    for item in results:
        print(f"[{item['status']}] {item['check']}")
        print(f"       {item['details']}")

    print("\n" + "=" * 68)
    print(f"TOTAL PASSED: {passed}")
    print(f"TOTAL FAILED: {failed}")
    print("=" * 68)
    print(f"\nText report saved: {REPORT_FILE}")
    print(f"JSON details saved: {DETAIL_FILE}")


if __name__ == "__main__":
    main()
