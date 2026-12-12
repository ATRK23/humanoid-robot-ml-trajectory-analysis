import argparse
from pathlib import Path
import pandas as pd

from data.excluded_episodes import EXCLUDED_EPISODES

from src.preprocess import (
    load_active_trajectory,
    resample_trajectory
)
from src.feature_extraction import extract_features
from src.classifier import (
    train_classifiers,
    predict_episode,
    fit_success_calibrator
)
from src.clustering import (
    train_clustering,
    predict_cluster
)
from src.scoring import (
    prepare_motion,
    fit_score_reference,
    compute_score
)

DATA_DIR = Path(__file__).resolve().parent / "data"


def load_dataset(include_motions=False):
    """Load labeled training episodes."""

    episodes = []
    motions = []

    for dataset in ["real", "simulation"]:
        for label in ["success", "fail"]:

            folder = DATA_DIR / dataset / "csv" / label
            if not folder.is_dir():
                raise FileNotFoundError(f"Missing training folder: {folder}")

            for file in sorted(folder.glob("*.csv")):

                relative_path = file.relative_to(
                    DATA_DIR
                ).as_posix()

                if relative_path in EXCLUDED_EPISODES:
                    continue

                trajectory, active_arm, duration = (
                    load_active_trajectory(file)
                )

                features = extract_features(
                    resample_trajectory(trajectory)
                )

                features.update({
                    "episode": file.stem,
                    "dataset": dataset,
                    "active_arm": active_arm,
                    "duration": duration,
                    "label": int(label == "success")
                })

                episodes.append(features)

                if include_motions:
                    motions.append(
                        prepare_motion(trajectory)
                    )

    if not episodes:
        raise ValueError(
            f"No training episodes found in {DATA_DIR}"
        )

    df = pd.DataFrame(episodes)

    if include_motions:
        return df, motions

    return df


def main():
    parser = argparse.ArgumentParser(
        description="Robot trajectory analysis"
    )

    parser.add_argument(
        "csv",
        nargs="*",
        type=Path,
        help="CSV episodes to analyze"
    )

    args = parser.parse_args()

    for csv_path in args.csv:
        if not csv_path.is_file():
            parser.error(f"CSV file not found: {csv_path}")

    # Load training data
    df, motions = load_dataset(include_motions=True)

    # Classification
    models = train_classifiers(df)

    calibrator = fit_success_calibrator(
        models["SVM"], df
    )

    # Clustering
    cluster_model = train_clustering(df)

    # Scoring references
    score_reference = fit_score_reference(
        motions,
        df["label"].to_numpy()
    )

    print(
        f"Models trained on {len(df)} episodes."
    )

    # Analyze unknown episodes
    for csv_path in args.csv:
        result = predict_episode(models, csv_path)

        cluster_result = predict_cluster(
            cluster_model,
            result["features"]
        )

        probability = float(
            calibrator.predict_proba(
                [[result["decision_score"]]]
            )[0, 1]
        )

        motion = prepare_motion(
            result["trajectory"]
        )

        score_result = compute_score(
            motion,
            probability,
            score_reference
        )

        # Results
        print(f"\nEpisode: {csv_path}")

        print("\nClassification:")

        for name, prediction in result["predictions"].items():
            print(f"  {name:22} {prediction}")

        print(f"  Final prediction: {result['label']}")
        print(f"  Decision score: {result['decision_score']:.3f}")
        print(f"  Success probability: {probability:.1%}")

        print("\nClustering:")
        print(f"  Cluster: {cluster_result['cluster']}")
        print(f"  Behavior: {cluster_result['cluster_label']}")

        print("\nScoring:")
        print(f"  Quality score: {score_result['quality_score']:.2f}/100")
        print(f"  Smoothness: {score_result['smoothness'] * 100:.2f}/100")
        print(f"  Path economy: {score_result['path_economy'] * 100:.2f}/100")
        print(f"  Terminal stability: {score_result['terminal_stability'] * 100:.2f}/100")

        print("\nEpisode information:")
        print(f"  Active arm: {result['active_arm']}")
        print(f"  Duration: {result['duration']:.2f} s")

        print("-" * 60)


if __name__ == "__main__":
    main()
