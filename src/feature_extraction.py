from pathlib import Path
import matplotlib.pyplot as plt


ARM = ['sh_p', 'sh_r', 'sh_y', 'el_p']
WRIST = ['wr_y', 'wr_p', 'wr_r']
HAND = ['thumb', 'thumb_aux', 'index', 'middle', 'ring', 'pinky']


BASE_FEATURES = [
    'arm_range',
    'arm_movement',
    'arm_final_std',
    'wrist_range',
    'wrist_movement',
    'wrist_final_std',
    'hand_range',
    'hand_movement',
    'hand_final_std'
]

RELATIVE_FEATURES = [
    'arm_movement_ratio',
    'arm_final_ratio',
    'wrist_movement_ratio',
    'wrist_final_ratio',
    'hand_movement_ratio',
    'hand_final_ratio'
]

FEATURES = BASE_FEATURES + RELATIVE_FEATURES


def extract_features(trajectory):
    """Extract 15 movement features from one episode."""

    features = {}
    groups = {'arm': ARM, 'wrist': WRIST, 'hand': HAND}

    for name, joints in groups.items():

        values = trajectory[joints]
        final = values.iloc[-max(2, len(values) // 5):]

        # Absolute features
        movement_range = (values.max() - values.min()).mean()
        movement = values.diff().abs().sum().mean()
        final_std = final.std(ddof=0).mean()

        features[f'{name}_range'] = movement_range
        features[f'{name}_movement'] = movement
        features[f'{name}_final_std'] = final_std

        # Relative features
        denominator = max(movement_range, 1e-8)

        features[f'{name}_movement_ratio'] = movement / denominator
        features[f'{name}_final_ratio'] = final_std / denominator

    return features


def analyze_features(df):

    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    # Median values
    print("\nMedian values by dataset and label:")
    print(
        df.groupby(["dataset", "label"])[FEATURES]
        .median().round(3).T
    )

    # Boxplots
    for dataset in ["real", "simulation"]:

        subset = df[df["dataset"] == dataset]

        subset.boxplot(
            column=FEATURES,
            by="label",
            figsize=(16, 12),
            layout=(5, 3)
        )

        plt.suptitle(f"Feature distribution - {dataset}")
        plt.tight_layout()
        plt.savefig(output_dir / f"boxplots_{dataset}.png")
        plt.close()

    # Correlation matrix
    correlation = df[FEATURES].corr()

    plt.figure(figsize=(12, 10))
    plt.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)

    plt.colorbar()
    plt.xticks(range(len(FEATURES)), FEATURES, rotation=90)
    plt.yticks(range(len(FEATURES)), FEATURES)

    plt.title("Feature correlation matrix")
    plt.tight_layout()
    plt.savefig(output_dir / "feature_correlation.png")
    plt.close()