
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "processed" / "player_performance.csv"
OUTPUT_DIR = ROOT / "results" / "pca"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "runs",
    "fours",
    "sixes",
    "balls_faced",
    "dismissals",
    "batting_average",
    "strike_rate",
    "boundary_runs",
    "legal_balls",
    "runs_conceded",
    "wickets",
    "overs",
    "economy",
    "bowling_average",
    "bowling_strike_rate",
    "matches_played",
]


def main():
    print("IPL ANALYTICS - PHASE 12: PLAYER PERFORMANCE PCA")

    df = pd.read_csv(INPUT_FILE)

    if "player" not in df.columns:
        raise ValueError("Player column is missing.")

    missing_features = [
        feature for feature in FEATURES if feature not in df.columns
    ]

    if missing_features:
        raise ValueError(f"Missing PCA features: {missing_features}")

    if df["player"].duplicated().any():
        raise ValueError("Duplicate player names found. Inspect before PCA.")

    X = df[FEATURES].apply(pd.to_numeric, errors="coerce")

    if X.isnull().any().any():
        raise ValueError("Missing or non-numeric PCA values detected.")

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Infinite values detected in PCA features.")

    # Standardize features so large-scale statistics do not dominate.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Fit PCA with all components to inspect explained variance.
    pca = PCA()
    transformed = pca.fit_transform(X_scaled)

    explained_variance = pca.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance)

    variance_df = pd.DataFrame({
        "principal_component": [
            f"PC{i + 1}" for i in range(len(explained_variance))
        ],
        "explained_variance_ratio": explained_variance,
        "explained_variance_percent": explained_variance * 100,
        "cumulative_variance_percent": cumulative_variance * 100,
    })

    variance_df.to_csv(
        OUTPUT_DIR / "explained_variance.csv",
        index=False
    )

    # Determine the number of components needed for 80% variance.
    components_80 = int(
        np.argmax(cumulative_variance >= 0.80) + 1
    )

    # Save transformed player coordinates.
    scores_df = pd.DataFrame(
        transformed[:, :components_80],
        columns=[f"PC{i + 1}" for i in range(components_80)]
    )

    scores_df.insert(0, "player", df["player"])

    scores_df.to_csv(
        OUTPUT_DIR / "player_pca_scores.csv",
        index=False
    )

    # Save feature loadings.
    loadings_df = pd.DataFrame(
        pca.components_.T,
        index=FEATURES,
        columns=[
            f"PC{i + 1}" for i in range(len(FEATURES))
        ]
    )

    loadings_df.index.name = "feature"

    loadings_df.to_csv(
        OUTPUT_DIR / "pca_feature_loadings.csv"
    )

    # Explained variance plot.
    plt.figure(figsize=(10, 6))
    plt.bar(
        variance_df["principal_component"],
        variance_df["explained_variance_percent"]
    )
    plt.xlabel("Principal Components")
    plt.ylabel("Explained Variance (%)")
    plt.title("PCA Explained Variance - IPL Player Performance")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "explained_variance.png",
        dpi=300
    )
    plt.close()

    # Cumulative explained variance plot.
    plt.figure(figsize=(10, 6))
    plt.plot(
        range(1, len(cumulative_variance) + 1),
        cumulative_variance * 100,
        marker="o"
    )
    plt.axhline(
        y=80,
        linestyle="--",
        label="80% variance"
    )
    plt.xlabel("Number of Principal Components")
    plt.ylabel("Cumulative Explained Variance (%)")
    plt.title("Cumulative PCA Explained Variance")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "cumulative_explained_variance.png",
        dpi=300
    )
    plt.close()

    # First two principal components.
    plt.figure(figsize=(10, 7))
    plt.scatter(
        transformed[:, 0],
        transformed[:, 1],
        alpha=0.6
    )
    plt.xlabel(
        f"PC1 ({explained_variance[0] * 100:.2f}%)"
    )
    plt.ylabel(
        f"PC2 ({explained_variance[1] * 100:.2f}%)"
    )
    plt.title("IPL Players - First Two Principal Components")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "player_pca_scatter.png",
        dpi=300
    )
    plt.close()

    # Save summary.
    summary = {
        "players_analyzed": int(len(df)),
        "original_features": int(len(FEATURES)),
        "components_for_80_percent_variance": components_80,
        "variance_explained_by_selected_components": float(
            cumulative_variance[components_80 - 1]
        ),
        "first_component_variance": float(explained_variance[0]),
        "second_component_variance": float(explained_variance[1]),
        "standardization": "StandardScaler",
        "pca_method": "scikit-learn PCA",
    }

    with open(
        OUTPUT_DIR / "pca_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    report = [
        "IPL ANALYTICS - PHASE 12 PCA REPORT",
        "=" * 55,
        f"Players analyzed: {len(df)}",
        f"Original numerical features: {len(FEATURES)}",
        f"Components required for 80% variance: {components_80}",
        (
            "Variance explained by selected components: "
            f"{cumulative_variance[components_80 - 1] * 100:.2f}%"
        ),
        "",
        "EXPLAINED VARIANCE",
        "-" * 55,
        variance_df.to_string(index=False),
        "",
        "PCA uses standardized player statistics.",
        "PCA is exploratory and does not establish player quality.",
        "Zero bowling statistics are retained as recorded.",
    ]

    (OUTPUT_DIR / "pca_report.txt").write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print("\nPCA completed successfully.")
    print(f"Players analyzed: {len(df)}")
    print(f"Original features: {len(FEATURES)}")
    print(f"Components for 80% variance: {components_80}")
    print(
        "Variance explained: "
        f"{cumulative_variance[components_80 - 1] * 100:.2f}%"
    )
    print(f"\nOutput folder: {OUTPUT_DIR}")
    print("\nExplained variance:")
    print(variance_df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
