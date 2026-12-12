import pandas as pd

from sklearn.cluster import KMeans
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


CLUSTER_FEATURES = [
    "arm_movement",
    "hand_final_ratio"
]

N_CLUSTERS = 3


def train_clustering(df):
    """Train K-Means on the selected movement features."""

    model = make_pipeline(
        StandardScaler(),
        KMeans(
            n_clusters=N_CLUSTERS,
            n_init=30,
            random_state=42
        )
    )

    return model.fit(df[CLUSTER_FEATURES])


def get_cluster_names(model):
    """Assign descriptive names based on cluster centers."""

    centers = model.named_steps["kmeans"].cluster_centers_

    high_hand = int(centers[:, 1].argmax())
    high_arm = int(centers[:, 0].argmax())

    if high_hand == high_arm:
        raise ValueError("Cluster profiles need to be reviewed.")

    moderate = next(
        i for i in range(N_CLUSTERS)
        if i not in [high_hand, high_arm]
    )

    return {
        moderate: "Moderate arm motion, stable final hand",
        high_hand: "High final hand variability",
        high_arm: "Extensive arm motion"
    }


def predict_cluster(model, features):
    """Assign an unknown episode to a movement cluster."""

    X = pd.DataFrame([features])[CLUSTER_FEATURES]

    cluster = int(model.predict(X)[0])

    return {
        "cluster": cluster,
        "cluster_label": get_cluster_names(model)[cluster]
    }