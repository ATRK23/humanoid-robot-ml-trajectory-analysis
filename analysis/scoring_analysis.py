import numpy as np
import pandas as pd

from main import DATA_DIR
from data.excluded_episodes import EXCLUDED_EPISODES

from src.preprocess import (
    load_active_trajectory,
    ARM_JOINTS
)

from src.scoring import (
    MOTION_FEATURES,
    prepare_motion,
    fit_joint_ranges,
    extract_motion_metrics
)

from pathlib import Path

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, brier_score_loss

from src.preprocess import resample_trajectory
from src.feature_extraction import extract_features

from src.classifier import (
    FINAL_FEATURES,
    train_classifiers,
    fit_success_calibrator
)

from src.scoring import (
    fit_score_reference,
    compute_score
)


import matplotlib.pyplot as plt

from main import load_dataset

from src.clustering import (
    CLUSTER_FEATURES,
    train_clustering,
    get_cluster_names
)

def load_motions():
    """Load training trajectories and their metadata."""

    episodes = []

    for dataset in ["real", "simulation"]:
        for label in ["success", "fail"]:

            folder = DATA_DIR / dataset / "csv" / label

            for path in sorted(folder.glob("*.csv")):

                relative_path = path.relative_to(
                    DATA_DIR
                ).as_posix()

                if relative_path in EXCLUDED_EPISODES:
                    continue

                trajectory, active_arm, duration = (
                    load_active_trajectory(path)
                )

                episodes.append({
                    "episode": path.stem,
                    "dataset": dataset,
                    "label": int(label == "success"),
                    "trajectory": trajectory
                })

    return episodes


def analyze_motion_metrics(episodes, frequency=None):

    motions = []

    for episode in episodes:

        trajectory = episode["trajectory"]

        if frequency is None:

            motion = (
                trajectory.index.to_numpy(dtype=float),
                trajectory[ARM_JOINTS].to_numpy(dtype=float)
            )

        else:

            motion = prepare_motion(
                trajectory,
                frequency=frequency
            )

        motions.append(motion)

    ranges = fit_joint_ranges(motions)

    rows = []

    for episode, motion in zip(episodes, motions):

        metrics = extract_motion_metrics(
            motion, ranges
        )

        rows.append({
            "episode": episode["episode"],
            "dataset": episode["dataset"],
            "label": episode["label"],
            **metrics
        })

    df = pd.DataFrame(rows)

    print("\nJoint ranges:")
    print(pd.Series(ranges, index=ARM_JOINTS).round(4))

    print("\nMedian metrics by domain:")
    print(
        df.groupby("dataset")[MOTION_FEATURES]
        .median().round(3)
    )

    print("\nMedian metrics by domain and label:")
    print(
        df.groupby(["dataset", "label"])[MOTION_FEATURES]
        .median().round(3)
    )

    means = df.groupby("dataset")[MOTION_FEATURES].mean()

    shift = (
        (means.loc["real"] - means.loc["simulation"]).abs()
        / df[MOTION_FEATURES].std()
    )

    print("\nDomain shift:")
    print(shift.round(3))

    print(
        "\nAll metrics finite:",
        np.isfinite(df[MOTION_FEATURES]).all().all()
    )

    return df



def evaluate_scoring(episodes):
    """Evaluate scoring with training-only references."""

    rows = []
    motions = []

    for episode in episodes:

        trajectory = episode["trajectory"]

        features = extract_features(
            resample_trajectory(trajectory)
        )

        rows.append({
            "episode": episode["episode"],
            "dataset": episode["dataset"],
            "label": episode["label"],
            **features
        })

        motions.append(prepare_motion(trajectory))

    df = pd.DataFrame(rows)

    y = df["label"].to_numpy()

    strata = (
        df["dataset"].astype(str)
        + "_"
        + df["label"].astype(str)
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    results = []

    for fold, (train_idx, test_idx) in enumerate(
        cv.split(df, strata),
        start=1
    ):

        train = df.iloc[train_idx]
        test = df.iloc[test_idx]

        # Train the existing classifiers
        models = train_classifiers(train)
        svm = models["SVM"]

        # Inner CV calibration
        calibrator = fit_success_calibrator(svm, train)

        decisions = svm.decision_function(
            test[FINAL_FEATURES]
        )

        probabilities = calibrator.predict_proba(
            decisions.reshape(-1, 1)
        )[:, 1]

        train_motions = [
            motions[i] for i in train_idx
        ]

        # Original physical metric
        original_ref = fit_score_reference(
            train_motions,
            y[train_idx],
            smoothness_key="arm_jerk_rms"
        )

        # Adapted dimensionless metric
        adapted_ref = fit_score_reference(
            train_motions,
            y[train_idx]
        )

        for j, idx in enumerate(test_idx):

            probability = probabilities[j]

            original = compute_score(
                motions[idx],
                probability,
                original_ref
            )

            adapted = compute_score(
                motions[idx],
                probability,
                adapted_ref
            )

            score_70 = 100 * (
                0.70 * probability
                + 0.12 * adapted["smoothness"]
                + 0.08 * adapted["path_economy"]
                + 0.10 * adapted["terminal_stability"]
            )

            results.append({
                "episode": df.iloc[idx]["episode"],
                "dataset": df.iloc[idx]["dataset"],
                "label": y[idx],
                "fold": fold,
                "decision_score": decisions[j],
                "score_original": original["quality_score"],
                "score_adapted_70": score_70,
                **adapted
            })

    scores = pd.DataFrame(results)

    score_columns = [
        "decision_score",
        "p_success",
        "score_original",
        "quality_score",
        "score_adapted_70"
    ]

    print("\n--- Scoring comparison: ROC AUC ---")

    for domain in ["all", "real", "simulation"]:

        subset = (
            scores if domain == "all"
            else scores[scores["dataset"] == domain]
        )

        print(f"\n{domain.upper()}")

        for column in score_columns:

            auc = roc_auc_score(
                subset["label"],
                subset[column]
            )

            print(f"{column:22} {auc:.3f}")

    print("\n--- Probability calibration ---")

    print(
        "Brier score:",
        round(
            brier_score_loss(
                scores["label"],
                scores["p_success"]
            ),
            3
        )
    )

    print("\n--- Mean score by domain and label ---")

    print(
        scores.groupby(["dataset", "label"])[
            ["score_original",
             "quality_score",
             "score_adapted_70"]
        ].mean().round(2)
    )

    print("\n--- Mean quality components by domain ---")

    print(
        scores.groupby("dataset")[
            ["p_success",
             "smoothness",
             "path_economy",
             "terminal_stability"]
        ].mean().round(3)
    )

    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    scores.to_csv(
        output_dir / "episode_scores_oof.csv",
        index=False
    )

    print("\nScores saved in results/episode_scores_oof.csv")

    return scores



def analyze_scores_by_cluster(scores):
    """Analyze the relationship between scoring and clustering."""

    df = load_dataset()

    # Fit clustering on the reference dataset
    model = train_clustering(df)

    df["cluster"] = model.predict(df[CLUSTER_FEATURES])

    df["cluster_name"] = df["cluster"].map(
        get_cluster_names(model)
    )

    # Match out-of-fold scores with cluster assignments
    scores = scores.merge(
        df[[
            "episode",
            "dataset",
            "label",
            "cluster",
            "cluster_name"
        ]],
        on=["episode", "dataset", "label"],
        how="inner",
        validate="one_to_one"
    )

    if len(scores) != len(df):
        raise ValueError("Some episode scores are missing.")

    components = [
        "p_success",
        "smoothness",
        "path_economy",
        "terminal_stability"
    ]

    print("\n--- Mean scores by cluster ---")

    summary = scores.groupby("cluster").agg(
        episodes=("episode", "size"),
        success_rate=("label", "mean"),
        quality_score=("quality_score", "mean"),
        smoothness=("smoothness", "mean"),
        path_economy=("path_economy", "mean"),
        terminal_stability=("terminal_stability", "mean")
    )

    print(summary.round(3).to_string())

    print("\n--- Scores by cluster and domain ---")

    print(
        scores.groupby(["cluster", "dataset"])[
            ["quality_score"] + components
        ].mean().round(3).to_string()
    )

    print("\n--- Scores by cluster and label ---")

    print(
        scores.groupby(["cluster", "label"]).agg(
            episodes=("episode", "size"),
            mean_score=("quality_score", "mean"),
            std_score=("quality_score", "std")
        ).round(3).to_string()
    )

    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    # Score distributions by outcome
    fig, ax = plt.subplots(figsize=(8, 6))

    groups = [
        scores[
            (scores["dataset"] == domain)
            & (scores["label"] == label)
        ]["quality_score"].to_numpy()

        for domain in ["real", "simulation"]
        for label in [0, 1]
    ]

    ax.boxplot(groups)

    ax.set_xticks(
        [1, 2, 3, 4],
        ["Real Fail", "Real Success",
         "Sim Fail", "Sim Success"]
    )

    ax.set_ylabel("Quality score / 100")
    ax.set_ylim(0, 100)
    ax.set_title("Quality score by domain and outcome")
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()
    fig.savefig(
        output_dir / "score_distributions.png",
        dpi=200
    )

    plt.close(fig)

    # Mean quality components by cluster
    profiles = scores.groupby("cluster")[components].mean()

    ax = (profiles * 100).plot.bar(
        figsize=(10, 6),
        rot=0
    )

    ax.set_title("Quality components by cluster")
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Component score / 100")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.2)

    plt.tight_layout()
    plt.savefig(
        output_dir / "cluster_quality_profiles.png",
        dpi=200
    )

    plt.close()

    scores.to_csv(
        output_dir / "episode_scores_with_clusters.csv",
        index=False
    )

    print("\nScoring plots and cluster analysis saved.")

    return scores


def main():

    episodes = load_motions()

    print("Number of training episodes:", len(episodes))

    scores = evaluate_scoring(episodes)

    analyze_scores_by_cluster(scores)


if __name__ == "__main__":
    main()