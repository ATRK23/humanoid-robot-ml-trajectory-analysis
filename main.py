from pathlib import Path
import pandas as pd

from src.preprocess import preprocess_episode
from src.feature_extraction import FEATURES, extract_features, analyze_features
from src.classifier import (
    evaluate_classifiers,
    evaluate_ablation,
    evaluate_cross_domain,
    evaluate_nested_cv
)
from src.classifier import (
    train_final_classifier,
    predict_episode
)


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
    
    # Baseline classification
    evaluate_classifiers(df)

    # Feature ablation and combinations
    evaluate_ablation(df)

    # Cross-domain validation: all features
    print("\n--- Cross-domain: All features ---")
    evaluate_cross_domain(df)

    # Cross-domain validation: arm features
    arm_features = [
        f for f in FEATURES
        if f.startswith("arm_")
    ]

    print("\n--- Cross-domain: Arm features ---")
    evaluate_cross_domain(df, arm_features)
    
        # Previous experiments
    # evaluate_classifiers(df)
    # evaluate_ablation(df)
    # evaluate_cross_domain(df)

    # Nested cross-validation
    evaluate_nested_cv(df)
    
        # Final classifier
    model = train_final_classifier(df)

    # Prediction test on one CSV
    test_file = next(
        (DATA_DIR / "real" / "csv" / "success").glob("*.csv")
    )

    result = predict_episode(model, test_file)

    print("\nPrediction example:")
    print("Episode:", test_file.name)

    for key, value in result.items():
        print(f"{key}: {value}")
    
    #analyze_features(df)