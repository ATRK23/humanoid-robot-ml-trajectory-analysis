
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    silhouette_score,
    normalized_mutual_info_score,
    adjusted_rand_score
)

from main import load_dataset, DATA_DIR
from src.preprocess import preprocess_episode
from src.feature_extraction import FEATURES, ARM, HAND
from src.clustering import (
    CLUSTER_FEATURES,
    train_clustering,
    get_cluster_names
)


RESULTS_DIR = Path("results")


def get_model(name, k):
    """Create a clustering model."""

    if name == "K-Means":
        return KMeans(
            n_clusters=k,
            n_init=30,
            random_state=42
        )

    if name == "Ward":
        return AgglomerativeClustering(
            n_clusters=k,
            linkage="ward"
        )

    if name == "GMM":
        return GaussianMixture(
            n_components=k,
            covariance_type="full",
            n_init=10,
            reg_covar=1e-6,
            random_state=42
        )

    raise ValueError(f"Unknown model: {name}")


def compare_algorithms(df):
    """Compare clustering algorithms and their stability."""

    raw = df[CLUSTER_FEATURES].to_numpy()
    X = StandardScaler().fit_transform(raw)

    rng = np.random.default_rng(42)

    # Identical subsets for all experiments
    subsets = [
        np.sort(
            rng.choice(
                len(df),
                int(0.8 * len(df)),
                replace=False
            )
        )
        for _ in range(20)
    ]

    rows = []

    for name in ["K-Means", "Ward", "GMM"]:

        for k in range(2, 7):

            labels = get_model(name, k).fit_predict(X)

            scores = []

            # Stability analysis
            for idx in subsets:

                X_sub = StandardScaler().fit_transform(
                    raw[idx]
                )

                sub_labels = get_model(
                    name, k
                ).fit_predict(X_sub)

                scores.append(
                    adjusted_rand_score(
                        labels[idx],
                        sub_labels
                    )
                )

            rows.append({
                "Model": name,
                "K": k,
                "Silhouette": silhouette_score(X, labels),
                "Domain NMI": normalized_mutual_info_score(
                    df["dataset"], labels
                ),
                "ARI mean": np.mean(scores),
                "ARI std": np.std(scores),
                "Min size": np.unique(
                    labels,
                    return_counts=True
                )[1].min()
            })

    results = pd.DataFrame(rows)

    print("\nAlgorithm comparison:")
    print(results.round(3).to_string(index=False))

    results.to_csv(
        RESULTS_DIR / "clustering_comparison.csv",
        index=False
    )


def plot_clusters(df, model):
    """Visualize episodes and cluster centers."""

    fig, ax = plt.subplots(figsize=(10, 7))

    names = get_cluster_names(model)

    for cluster in sorted(names):

        for domain, marker in [
            ("real", "o"),
            ("simulation", "^")
        ]:

            subset = df[
                (df["cluster"] == cluster)
                & (df["dataset"] == domain)
            ]

            ax.scatter(
                subset["arm_movement"],
                subset["hand_final_ratio"],
                color=f"C{cluster}",
                marker=marker,
                alpha=0.75,
                label=f"C{cluster} - {domain}"
            )

    # Convert centroids back to the original feature scale
    centers = model.named_steps[
        "standardscaler"
    ].inverse_transform(
        model.named_steps["kmeans"].cluster_centers_
    )

    ax.scatter(
        centers[:, 0],
        centers[:, 1],
        c="black",
        marker="X",
        s=180,
        label="Centroids"
    )

    for i, center in enumerate(centers):

        ax.annotate(
            f"C{i}",
            center,
            xytext=(8, 8),
            textcoords="offset points"
        )

    ax.set(
        xlabel="Arm movement",
        ylabel="Hand final ratio",
        title="K-Means clusters"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / "clusters.png",
        dpi=200
    )

    plt.close(fig)


def plot_trajectories(df):
    """Visualize representative robot trajectories."""

    representatives = (
        df.sort_values("centroid_distance")
        .groupby(["cluster", "dataset"])
        .head(1)
        .sort_values(["cluster", "dataset"])
    )

    print("\nRepresentative episodes by cluster and domain:")

    print(
        representatives[
            ["cluster", "dataset", "episode", "label"]
        ].to_string(index=False)
    )

    fig, axes = plt.subplots(
        len(representatives),
        2,
        figsize=(14, 3 * len(representatives)),
        squeeze=False
    )

    for i, (_, row) in enumerate(
        representatives.iterrows()
    ):

        label = "success" if row["label"] == 1 else "fail"

        path = (
            DATA_DIR
            / row["dataset"]
            / "csv"
            / label
            / f"{row['episode']}.csv"
        )

        trajectory, _, _ = preprocess_episode(path)

        title = (
            f"C{row['cluster']} - "
            f"{row['dataset']} - "
            f"{row['episode']}"
        )

        for j, (group, joints) in enumerate([
            ("Arm", ARM),
            ("Hand", HAND)
        ]):

            ax = axes[i, j]

            for joint in joints:

                ax.plot(
                    trajectory.index,
                    trajectory[joint],
                    label=joint
                )

            # Highlight the final 20% of the episode
            ax.axvspan(
                0.8, 1.0,
                color="gray",
                alpha=0.15
            )

            ax.set(
                title=f"{title} - {group}",
                xlabel="Relative time",
                ylabel="Joint position"
            )

            ax.legend(fontsize=8)
            ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / "representative_trajectories.png",
        dpi=200
    )

    plt.close(fig)


def main():

    RESULTS_DIR.mkdir(exist_ok=True)

    df = load_dataset()

    # Domain shift analysis
    means = df.groupby("dataset")[FEATURES].mean()

    shift = (
        (means.loc["real"] - means.loc["simulation"]).abs()
        / df[FEATURES].std()
    )

    print("\nDomain shift by feature:")
    print(shift.sort_values().round(3))

    # Initial clustering with all 15 features
    print("\nAll features - K-Means baseline:")

    X = StandardScaler().fit_transform(df[FEATURES])

    for k in range(2, 7):

        labels = get_model(
            "K-Means", k
        ).fit_predict(X)

        print(
            f"K={k} | "
            f"Silhouette: {silhouette_score(X, labels):.3f} | "
            f"Domain NMI: "
            f"{normalized_mutual_info_score(df['dataset'], labels):.3f}"
        )

    # Compare the three clustering algorithms
    compare_algorithms(df)

    # Final clustering
    model = train_clustering(df)

    df["cluster"] = model.predict(
        df[CLUSTER_FEATURES]
    )

    df["cluster_name"] = df["cluster"].map(
        get_cluster_names(model)
    )

    distances = model.transform(
        df[CLUSTER_FEATURES]
    )

    df["centroid_distance"] = distances[
        np.arange(len(df)),
        df["cluster"].to_numpy()
    ]

    print("\nCluster names:")
    print(pd.Series(get_cluster_names(model)))

    print("\nCluster profiles:")

    print(
        df.groupby("cluster")[
            CLUSTER_FEATURES + [
                "hand_final_std",
                "duration"
            ]
        ].mean().round(3)
    )

    print("\nReal / Sim distribution:")
    print(pd.crosstab(df["cluster"], df["dataset"]))

    print("\nSuccess / Fail distribution:")
    print(pd.crosstab(df["cluster"], df["label"]))

    # Visualizations
    plot_clusters(df, model)
    plot_trajectories(df)

    print("\nAnalysis saved in results/")


if __name__ == "__main__":
    main()
