import argparse
from pathlib import Path

import pandas as pd

from main import load_dataset
from src.classifier import train_classifiers, predict_episode, fit_success_calibrator
from src.clustering import train_clustering, predict_cluster
from src.scoring import prepare_motion, fit_score_reference, compute_score


def main():
    parser = argparse.ArgumentParser(description="Analyze episodes and save results to CSV")
    parser.add_argument("csv", nargs="+", type=Path, help="CSV episodes to analyze")
    parser.add_argument("-o", "--output", type=Path, default=Path("results/test_results.csv"),
                        help="Output CSV file (default: results/test_results.csv)")
    args = parser.parse_args()

    for csv_path in args.csv:
        if not csv_path.is_file():
            parser.error(f"CSV file not found: {csv_path}")
        if csv_path.resolve() == args.output.resolve():
            parser.error("The output file must be different from the input files")

    df, motions = load_dataset(include_motions=True)
    models = train_classifiers(df)
    calibrator = fit_success_calibrator(models["SVM"], df)
    cluster_model = train_clustering(df)
    score_reference = fit_score_reference(motions, df["label"].to_numpy())

    rows = []
    for csv_path in args.csv:
        result = predict_episode(models, csv_path)
        cluster = predict_cluster(cluster_model, result["features"])
        probability = float(calibrator.predict_proba([[result["decision_score"]]])[0, 1])
        score = compute_score(prepare_motion(result["trajectory"]), probability, score_reference)

        rows.append({
            "episode": str(csv_path),
            "svm": result["predictions"]["SVM"],
            "random_forest": result["predictions"]["Random Forest"],
            "logistic_regression": result["predictions"]["Logistic Regression"],
            "final_prediction": result["label"],
            "decision_score": result["decision_score"],
            "success_probability": probability,
            "cluster": cluster["cluster"],
            "behavior": cluster["cluster_label"],
            "quality_score": score["quality_score"],
            "smoothness": score["smoothness"] * 100,
            "path_economy": score["path_economy"] * 100,
            "terminal_stability": score["terminal_stability"] * 100,
            "active_arm": result["active_arm"],
            "duration_seconds": result["duration"],
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False, float_format="%.4f")
    print(f"{len(rows)} episodes analyzed. Results saved to {args.output}")


if __name__ == "__main__":
    main()
