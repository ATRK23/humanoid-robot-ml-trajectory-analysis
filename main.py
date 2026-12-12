from pathlib import Path
import pandas as pd

from src.preprocess import preprocess_episode
from src.feature_extraction import FEATURES, extract_features, analyze_features
from data.excluded_episodes import EXCLUDED_EPISODES

import numpy as np

DATA_DIR = Path("data")


def load_dataset():
    episodes = []

    for dataset in ["real", "simulation"]:
        for label in ["success", "fail"]:

            folder = DATA_DIR / dataset / "csv" / label

            for file in sorted(folder.glob("*.csv")):

                relative_path = file.relative_to(DATA_DIR).as_posix()

                # Skip excluded episodes
                if relative_path in EXCLUDED_EPISODES:
                    continue

                # Preprocessing
                trajectory, active_arm, duration = preprocess_episode(file)

                # Feature extraction
                features = extract_features(trajectory)

                # Episode information
                features["episode"] = file.stem
                features["dataset"] = dataset
                features["active_arm"] = active_arm
                features["duration"] = duration
                features["label"] = 1 if label == "success" else 0

                episodes.append(features)

    return pd.DataFrame(episodes)


if __name__ == "__main__":

    df = load_dataset()

    print(df.head())
    print("\nDataset shape:", df.shape)

    print("\nEpisode distribution:")
    print(df.groupby(["dataset", "label"]).size())

    print("\nMissing values:")
    print(df.isna().sum())
    
    print("\nNumber of features:", len(FEATURES))
    print("\nFeature statistics:")
    print(df[FEATURES].describe().round(3))
    
    print("All features are finite:",
      np.isfinite(df[FEATURES].to_numpy()).all())
    
    #analyze_features(df)