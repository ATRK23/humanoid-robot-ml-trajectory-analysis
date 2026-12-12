"""Episode-level classification and feature-group experiments."""
import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.feature_extraction import (
    FEATURES,
    BASE_FEATURES,
    RELATIVE_FEATURES
)


def get_models():
    return {
        'Dummy': DummyClassifier(strategy='most_frequent'),
        'Logistic Regression': make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)),
        'SVM (RBF)': make_pipeline(
            StandardScaler(), SVC(C=1.0, kernel='rbf', gamma='scale')),
        'Random Forest': RandomForestClassifier(
            n_estimators=200, max_depth=3, min_samples_leaf=3, random_state=42),
    }


def evaluate_classifiers(df):
    X = df[FEATURES]
    y = df['label'].astype(int)
    # Preserve both domain and label proportions in every fold.
    strata = df['dataset'].astype(str) + '_' + y.astype(str)
    if strata.value_counts().min() < 5:
        raise ValueError('At least five episodes per dataset/label group are required.')
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(cv.split(X, strata))
    results = {}
    for name, model in get_models().items():
        predictions = cross_val_predict(model, X, y, cv=splits)
        results[name] = predictions
        print(f'\n{name}')
        for group in ['all', 'real', 'simulation']:
            mask = np.ones(len(df), dtype=bool) if group == 'all' else df['dataset'].eq(group).to_numpy()
            true, pred = y.to_numpy()[mask], predictions[mask]
            print(f'{group:12} Accuracy: {accuracy_score(true, pred):.3f} | '
                  f'Balanced accuracy: {balanced_accuracy_score(true, pred):.3f} | '
                  f'F1 success: {f1_score(true, pred, zero_division=0):.3f}')
        print('Confusion matrix (rows=true, columns=predicted; fail, success):')
        print(confusion_matrix(y, predictions, labels=[0, 1]))
    return results


def train_classifier(df, model_name='Logistic Regression'):
    """Fit a selected model on all labeled training episodes after evaluation."""
    model = get_models()[model_name]
    return model.fit(df[FEATURES], df['label'].astype(int))


def evaluate_ablation(df):
    """Compare existing feature groups using identical stratified CV splits."""
    import pandas as pd
    from src.feature_extraction import BASE_FEATURES, RELATIVE_FEATURES

    arm_features = [
        f for f in FEATURES
        if f.startswith("arm_")
    ]

    wrist_features = [
        f for f in FEATURES
        if f.startswith("wrist_")
    ]

    hand_features = [
        f for f in FEATURES
        if f.startswith("hand_")
    ]

    feature_sets = {
        "All": FEATURES,
        "Absolute": BASE_FEATURES,
        "Relative": RELATIVE_FEATURES,

        "Arm": arm_features,
        "Wrist": wrist_features,
        "Hand": hand_features,

        "Arm + Wrist": arm_features + wrist_features,
        "Arm + Hand": arm_features + hand_features,
        "Wrist + Hand": wrist_features + hand_features
    }
    y = df['label'].astype(int)
    strata = df['dataset'].astype(str) + '_' + y.astype(str)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(cv.split(df[FEATURES], strata))
    real = df['dataset'].eq('real').to_numpy()
    sim = df['dataset'].eq('simulation').to_numpy()
    rows = []

    for group, features in feature_sets.items():
        X = df[features]
        for name, model in get_models().items():
            if name == 'Dummy':
                continue
            pred = cross_val_predict(model, X, y, cv=splits)
            ba_real = balanced_accuracy_score(y[real], pred[real])
            ba_sim = balanced_accuracy_score(y[sim], pred[sim])
            rows.append({
                'Features': group,
                'Model': name,
                'N': len(features),
                'Accuracy': accuracy_score(y, pred),
                'BA overall': balanced_accuracy_score(y, pred),
                'BA real': ba_real,
                'BA sim': ba_sim,
                'BA domain mean': (ba_real + ba_sim) / 2,
                'F1 success': f1_score(y, pred, zero_division=0),
            })
    results = pd.DataFrame(rows)
    results = results.sort_values('BA domain mean', ascending=False).reset_index(drop=True)
    print('\nAblation study (5-fold CV):')
    print(results.round(3).to_string(index=False))
    return results


def evaluate_cross_domain(df, features=None):
    """Train on one domain, evaluate on the other (no target fitting)."""
    import pandas as pd
    features = FEATURES if features is None else features
    rows = []
    for source, target in [('real', 'simulation'), ('simulation', 'real')]:
        train = df[df['dataset'].eq(source)]
        test = df[df['dataset'].eq(target)]
        for name, model in get_models().items():
            model.fit(train[features], train['label'])
            pred = model.predict(test[features])
            rows.append({
                'Train': source, 'Test': target, 'Model': name,
                'Accuracy': accuracy_score(test['label'], pred),
                'Balanced accuracy': balanced_accuracy_score(test['label'], pred),
                'F1 success': f1_score(test['label'], pred, zero_division=0),
            })
    results = pd.DataFrame(rows)
    print('\nCross-domain validation:')
    print(results.round(3).to_string(index=False))
    return results


def get_feature_sets():
    """Define all candidate feature subsets."""

    arm = [
        f for f in FEATURES if f.startswith("arm_")
    ]

    wrist = [
        f for f in FEATURES if f.startswith("wrist_")
    ]

    hand = [
        f for f in FEATURES if f.startswith("hand_")
    ]

    return {
        "Arm": arm,
        "Wrist": wrist,
        "Hand": hand,
        "Absolute": BASE_FEATURES,
        "Relative": RELATIVE_FEATURES,
        "Arm + Wrist": arm + wrist,
        "Arm + Hand": arm + hand,
        "Wrist + Hand": wrist + hand,
        "All": FEATURES
    }


def get_candidate_models():
    """Define a limited hyperparameter search space."""

    models = get_models()

    candidates = {
        "Logistic Regression": models["Logistic Regression"],
        "Random Forest": models["Random Forest"]
    }

    for C in [0.1, 1.0, 10.0]:

        for gamma in ["scale", 0.1]:

            name = f"SVM (C={C}, gamma={gamma})"

            candidates[name] = make_pipeline(
                StandardScaler(),
                SVC(
                    C=C,
                    gamma=gamma,
                    kernel="rbf"
                )
            )

    return candidates


def domain_balanced_accuracy(df, predictions):
    """Give equal importance to both environments."""

    y = df["label"].to_numpy()

    real = df["dataset"].eq("real").to_numpy()
    sim = df["dataset"].eq("simulation").to_numpy()

    ba_real = balanced_accuracy_score(
        y[real], predictions[real]
    )

    ba_sim = balanced_accuracy_score(
        y[sim], predictions[sim]
    )

    return (ba_real + ba_sim) / 2


def select_configuration(df, random_state=42):
    """Select features and model using inner CV."""

    y = df["label"].astype(int)

    strata = (
        df["dataset"].astype(str)
        + "_"
        + y.astype(str)
    )

    cv = StratifiedKFold(
        n_splits=4,
        shuffle=True,
        random_state=random_state
    )

    splits = list(cv.split(df, strata))

    feature_sets = get_feature_sets()
    candidates = get_candidate_models()

    best_score = -np.inf
    best_config = None

    for feature_name, features in feature_sets.items():

        X = df[features]

        for model_name, model in candidates.items():

            pred = cross_val_predict(
                model,
                X,
                y,
                cv=splits
            )

            score = domain_balanced_accuracy(df, pred)

            if score > best_score:

                best_score = score

                best_config = {
                    "feature_name": feature_name,
                    "features": features,
                    "model_name": model_name,
                    "model": model,
                    "inner_score": score
                }

    return best_config


def evaluate_nested_cv(df):
    """Evaluate the complete model selection procedure."""

    df = df.reset_index(drop=True)

    y = df["label"].astype(int)

    strata = (
        df["dataset"].astype(str)
        + "_"
        + y.astype(str)
    )

    outer_cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    predictions = np.full(len(df), -1, dtype=int)

    rows = []

    print("\n--- Nested Cross-Validation ---")

    for fold, (train_idx, test_idx) in enumerate(
        outer_cv.split(df, strata),
        start=1
    ):

        train = df.iloc[train_idx].reset_index(drop=True)
        test = df.iloc[test_idx].reset_index(drop=True)

        # Inner CV: select the best configuration
        config = select_configuration(train)

        features = config["features"]
        model = config["model"]

        # Train on the complete outer training fold
        model.fit(
            train[features],
            train["label"]
        )

        # Predict unseen outer test episodes
        pred = model.predict(test[features])

        predictions[test_idx] = pred

        test_score = domain_balanced_accuracy(
            test, pred
        )

        rows.append({
            "Fold": fold,
            "Features": config["feature_name"],
            "Model": config["model_name"],
            "Inner BA": config["inner_score"],
            "Outer BA": test_score
        })

        print(
            f"Fold {fold}: "
            f"{config['feature_name']} | "
            f"{config['model_name']} | "
            f"Inner BA: {config['inner_score']:.3f} | "
            f"Outer BA: {test_score:.3f}"
        )

    print("\nSelected configurations:")
    print(
        pd.DataFrame(rows)
        .round(3)
        .to_string(index=False)
    )

    print("\nNested CV performance:")

    for group in ["all", "real", "simulation"]:

        if group == "all":
            mask = np.ones(len(df), dtype=bool)
        else:
            mask = df["dataset"].eq(group).to_numpy()

        true = y.to_numpy()[mask]
        pred = predictions[mask]

        accuracy = accuracy_score(true, pred)

        balanced = balanced_accuracy_score(
            true, pred
        )

        f1 = f1_score(
            true, pred, zero_division=0
        )

        print(
            f"{group:12} "
            f"Accuracy: {accuracy:.3f} | "
            f"Balanced accuracy: {balanced:.3f} | "
            f"F1 success: {f1:.3f}"
        )

    print(
        "\nDomain mean balanced accuracy:",
        round(
            domain_balanced_accuracy(df, predictions),
            3
        )
    )

    print("\nConfusion matrix:")
    print(
        confusion_matrix(
            y, predictions, labels=[0, 1]
        )
    )

    return predictions


FINAL_FEATURES = [
    "arm_range",
    "arm_movement",
    "arm_final_std",
    "arm_movement_ratio",
    "arm_final_ratio"
]


def train_final_classifier(df):
    """Train the final classifier on all labeled episodes."""

    X = df[FINAL_FEATURES]
    y = df["label"].astype(int)

    model = make_pipeline(
        StandardScaler(),
        SVC(
            C=1.0,
            kernel="rbf",
            gamma="scale"
        )
    )

    model.fit(X, y)

    print("\nFinal classifier trained.")
    print("Training episodes:", len(df))
    print("Number of features:", len(FINAL_FEATURES))

    return model


def predict_episode(model, csv_path):
    """Predict success or failure from an unknown CSV."""

    from src.preprocess import preprocess_episode
    from src.feature_extraction import extract_features

    # Preprocessing
    trajectory, active_arm, duration = preprocess_episode(
        csv_path
    )

    # Feature extraction
    features = extract_features(trajectory)

    # Select the five input features
    X = pd.DataFrame([features])[FINAL_FEATURES]

    # Classification
    prediction = int(model.predict(X)[0])

    decision_score = float(
        model.decision_function(X)[0]
    )

    return {
        "prediction": prediction,
        "label": "Success" if prediction == 1 else "Fail",
        "decision_score": decision_score,
        "active_arm": active_arm,
        "duration": duration
    }