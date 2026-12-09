from pathlib import Path
import matplotlib.pyplot as plt

ARM = ['sh_p', 'sh_r', 'sh_y', 'el_p']
WRIST = ['wr_y', 'wr_p', 'wr_r']
HAND = ['thumb', 'thumb_aux', 'index', 'middle', 'ring', 'pinky']


def extract_features(trajectory):
    """Extract nine simple movement features from one preprocessed episode."""
    features = {}
    groups = {'arm': ARM, 'wrist': WRIST, 'hand': HAND}

    for name, joints in groups.items():
        values = trajectory[joints]
        final = values.iloc[-max(2, len(values) // 5):]

        features[f'{name}_range'] = (values.max() - values.min()).mean()
        features[f'{name}_movement'] = values.diff().abs().sum().mean()
        features[f'{name}_final_std'] = final.std(ddof=0).mean()

    return features



FEATURES = [
    "arm_range",
    "arm_movement",
    "arm_final_std",
    "wrist_range",
    "wrist_movement",
    "wrist_final_std",
    "hand_range",
    "hand_movement",
    "hand_final_std"
]


def analyze_features(df):

    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    # Compare median feature values
    print("\nMedian values by dataset and label:")
    print(
        df.groupby(["dataset", "label"])[FEATURES]
        .median().round(3).T
    )

    # Boxplots for each dataset
    for dataset in ["real", "simulation"]:

        subset = df[df["dataset"] == dataset]

        subset.boxplot(
            column=FEATURES,
            by="label",
            figsize=(13, 9),
            layout=(3, 3)
        )

        plt.suptitle(f"Feature distribution - {dataset}")
        plt.tight_layout()
        plt.savefig(output_dir / f"boxplots_{dataset}.png")
        plt.close()

    # Correlation matrix
    correlation = df[FEATURES].corr()

    plt.figure(figsize=(10, 8))
    plt.imshow(correlation, cmap="coolwarm",
               vmin=-1, vmax=1)

    plt.colorbar()
    plt.xticks(range(len(FEATURES)), FEATURES, rotation=90)
    plt.yticks(range(len(FEATURES)), FEATURES)

    plt.title("Feature correlation matrix")
    plt.tight_layout()
    plt.savefig(output_dir / "feature_correlation.png")
    plt.close()