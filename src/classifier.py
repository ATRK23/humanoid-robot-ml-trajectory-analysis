import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.preprocess import (
    load_active_trajectory,
    resample_trajectory
)
from src.feature_extraction import extract_features


FINAL_FEATURES = [
    "arm_range",
    "arm_movement",
    "arm_final_std",
    "arm_movement_ratio",
    "arm_final_ratio"
]


def train_classifiers(df):
    """Train three independent classifiers."""

    X = df[FINAL_FEATURES]
    y = df["label"].astype(int)

    models = {
        "SVM": make_pipeline(
            StandardScaler(),
            SVC(C=1.0, kernel="rbf", gamma="scale")
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=3,
            min_samples_leaf=3,
            random_state=42
        ),

        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        )
    }

    for model in models.values():
        model.fit(X, y)

    return models


def predict_episode(models, csv_path):
    """Predict an episode with each classifier."""

    trajectory, active_arm, duration = load_active_trajectory(
        csv_path
    )

    features = extract_features(
        resample_trajectory(trajectory)
    )

    X = pd.DataFrame([features])[FINAL_FEATURES]

    predictions = {}

    for name, model in models.items():
        prediction = int(model.predict(X)[0])
        predictions[name] = "Success" if prediction == 1 else "Fail"

    return {
        "prediction": int(models["SVM"].predict(X)[0]),
        "label": predictions["SVM"],
        "decision_score": float(models["SVM"].decision_function(X)[0]),
        "predictions": predictions,
        "active_arm": active_arm,
        "duration": duration,
        "features": features,
        "trajectory": trajectory
    }
    
def fit_success_calibrator(model, df):
    """Calibrate SVM decision scores using out-of-fold predictions."""

    X = df[FINAL_FEATURES]
    y = df["label"].astype(int)

    strata = (
        df["dataset"].astype(str)
        + "_"
        + y.astype(str)
    )

    cv = StratifiedKFold(
        n_splits=4,
        shuffle=True,
        random_state=42
    )

    splits = list(cv.split(X, strata))

    scores = cross_val_predict(
        model,
        X,
        y,
        cv=splits,
        method="decision_function"
    )

    calibrator = LogisticRegression(max_iter=1000)

    calibrator.fit(
        scores.reshape(-1, 1),
        y
    )

    return calibrator