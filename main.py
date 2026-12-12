import argparse
from pathlib import Path
import pandas as pd

from src.preprocess import preprocess_episode
from src.feature_extraction import extract_features
from src.classifier import train_classifiers, predict_episode
from src.clustering import train_clustering, predict_cluster

from data.excluded_episodes import EXCLUDED_EPISODES

DATA_DIR = Path(__file__).resolve().parent / "data"


def load_dataset():
    """Load and preprocess all labeled training episodes."""

    episodes = []

    for dataset in ["real", "simulation"]:
        for label in ["success", "fail"]:

            folder = DATA_DIR / dataset / "csv" / label

            for file in sorted(folder.glob("*.csv")):

                relative_path = file.relative_to(DATA_DIR).as_posix()

                if relative_path in EXCLUDED_EPISODES:
                    continue

                trajectory, active_arm, duration = preprocess_episode(file)
                features = extract_features(trajectory)

                features.update({
                    "episode": file.stem,
                    "dataset": dataset,
                    "active_arm": active_arm,
                    "duration": duration,
                    "label": int(label == "success")
                })

                episodes.append(features)

    if not episodes:
        raise ValueError(f"No training episodes found in {DATA_DIR}")

    return pd.DataFrame(episodes)


def main():
    parser = argparse.ArgumentParser(
        description="Robot trajectory classification"
    )

    parser.add_argument(
        "csv", nargs="*", type=Path,
        help="CSV episodes to classify"
    )

    args = parser.parse_args()

    for csv_path in args.csv:
        if not csv_path.is_file():
            parser.error(f"CSV file not found: {csv_path}")

    df = load_dataset()
    models = train_classifiers(df)
    
    cluster_model = train_clustering(df)

    print(f"{len(models)} classifiers trained on {len(df)} episodes.")

    for csv_path in args.csv:
        result = predict_episode(models, csv_path)
        
        cluster_result = predict_cluster(
            cluster_model,
            result["features"]
)

        print(f"\nEpisode: {csv_path.name}")

        for name, prediction in result["predictions"].items():
            print(f"  {name:22} {prediction}")

        print(f"  Final prediction: {result['label']}")
        print(f"  Decision score: {result['decision_score']:.3f}")
        print(f"  Cluster: {cluster_result['cluster']}")
        print(f"  Behavior: {cluster_result['cluster_label']}")

if __name__ == "__main__":
    main()