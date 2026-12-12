# Humanoid Robot ML Trajectory Analysis

Machine learning project developed at Hanyang University ERICA
in collaboration with Aei Robot, focusing on the Alice M1
humanoid robot.

The project analyzes joint trajectories recorded during
pick-and-place tasks in real-world and simulated environments.

## Project Objectives

The project addresses four main tasks:

1. Trajectory preprocessing and feature engineering.
2. Success/failure classification.
3. Interpretable movement behavior clustering.
4. Trajectory-based execution quality scoring.

The complete pipeline operates on CSV trajectory data without
requiring video input or prior knowledge of the episode's domain.

## Dataset

The original dataset contains 91 episodes:

- 48 real-world episodes.
- 43 simulated episodes.

After reviewing the video documentation, Real episode 41 was
relabeled from success to failure.

Three simulated episodes (25, 49 and 52) were excluded from
training because their outcomes could not be reliably confirmed.

The final training dataset contains 88 episodes:

| Dataset    | Success | Fail | Total |
|------------|--------:|-----:|------:|
| Real       | 26      | 22   | 48    |
| Simulation | 15      | 25   | 40    |
| Total      | 41      | 47   | 88    |

Excluded episodes are documented in `data/excluded_episodes.py`.

## Installation

The project was developed using Python 3.12.3.

Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the complete pipeline on a single CSV episode:

```bash
python3 main.py path/to/episode.csv
```

Multiple episodes can be analyzed in the same execution:

```bash
python3 main.py episode_1.csv episode_2.csv
```

Example using the provided datasets:

```bash
python3 main.py \
    data/real/csv/success/episode_000042.csv \
    data/simulation/csv/fail/episode_000025.csv
```

The models are trained once per execution using the labeled
reference dataset.

For each input episode, the program reports:

- Predictions from three independent classifiers.
- Final SVM prediction.
- SVM decision score.
- Estimated success probability.
- Movement behavior cluster.
- Execution quality score between 0 and 100.
- Individual motion quality components.
- Detected active arm.
- Episode duration.

## Methodology

### 1. Preprocessing and Feature Engineering

Real and simulated observation column names are harmonized
into a common representation.

The active arm is automatically selected according to the
combined movement ranges of its seven arm joints.

Each trajectory is resampled into 300 equally spaced points
along relative time.

Fifteen features are extracted from three joint groups:

- Arm.
- Wrist.
- Hand.

For each group, five features are computed:

- Movement range.
- Cumulative movement.
- Final movement standard deviation.
- Movement-to-range ratio.
- Final standard deviation-to-range ratio.

The original physical timestamps are preserved separately
for motion quality scoring.

### 2. Classification

Three independent classification models are trained:

- Support Vector Machine (RBF kernel).
- Random Forest.
- Logistic Regression.

Feature ablation identified the five arm features as the
most effective feature group among the tested configurations.

The SVM is used as the primary classifier.

Final SVM configuration:

- Kernel: RBF.
- C: 1.0.
- Gamma: scale.
- Standardization: StandardScaler.

A sigmoid calibration model is trained using out-of-fold SVM
decision scores to estimate success probabilities.

The calibrated probability is used for scoring and does
not replace the original SVM classification decision.

#### Classification Results

Five-fold cross-validation using the selected arm features:

| Model               | Accuracy | Balanced Accuracy |
|---------------------|---------:|------------------:|
| SVM                 | 68.2%    | 68.2%             |
| Random Forest       | 68.2%    | 67.6%             |
| Logistic Regression | 64.8%    | 64.1%             |
| Dummy baseline      | 53.4%    | 50.0%             |

Nested cross-validation of the model and feature selection
procedure achieved:

- Accuracy: 64.8%.
- Balanced accuracy: 64.7%.
- F1 score: 0.627.

The nested search favored SVM configurations with C=10.
The deployed model retains the more regularized C=1
configuration selected during the earlier ablation study.

### 3. Clustering

Three clustering algorithms were investigated:

- K-Means.
- Hierarchical Clustering (Ward linkage).
- Gaussian Mixture Model.

Fifteen configurations were evaluated using silhouette score,
domain association and subsampling stability.

K-Means with three clusters was selected using two features:

- Arm movement.
- Hand final variability ratio.

The selected configuration achieved:

- Silhouette score: 0.503.
- Domain NMI: 0.127.
- Mean stability ARI: 0.898.

The resulting movement behavior groups are:

| Behavior                               | Episodes |
|----------------------------------------|---------:|
| Moderate arm motion, stable final hand | 54       |
| High final hand variability            | 22       |
| Extensive arm motion                   | 12       |

Cluster names are derived from their centroid profiles.

Clusters describe movement behavior rather than directly
representing successful or failed executions.

### 4. Execution Quality Scoring

The Trajectory-Aware Task Execution Score combines estimated
task success with physical motion quality indicators.

The final score is defined as:

Q = 100 × (0.85P + 0.06S + 0.04E + 0.05T)

Where:

- P: Calibrated SVM success probability.
- S: Movement smoothness based on dimensionless jerk.
- E: Path economy relative to successful training episodes.
- T: Terminal arm stability during the final 0.5 seconds.

Motion metrics are computed using the seven joints of the
active arm, including the wrist.

Trajectories are smoothed using a Gaussian filter and
resampled at approximately 5 Hz in physical time.

All normalization references are estimated exclusively
from training episodes and remain fixed during inference.

The final score achieved an out-of-fold ROC AUC of 0.695
for distinguishing successful and failed episodes.

Mean out-of-fold scores:

| Dataset    | Success | Fail  |
|------------|--------:|------:|
| Real       | 57.00   | 45.99 |
| Simulation | 51.96   | 45.49 |

The quality score is a heuristic estimate of execution
quality, not a direct measurement of the object's final pose.

## Experimental Analysis

The experimental scripts are separated from the main
application to ensure reproducibility.

### Classification

```bash
python3 -m analysis.classification_analysis
```

Includes:

- Baseline model comparison.
- Feature ablation study.
- Cross-domain validation.
- Nested cross-validation.

### Clustering

```bash
python3 -m analysis.clustering_analysis
```

Includes:

- Feature domain shift analysis.
- Clustering algorithm comparison.
- Cluster number selection.
- Subsampling stability analysis.
- Cluster and trajectory visualizations.

### Scoring

```bash
python3 -m analysis.scoring_analysis
```

Includes:

- Out-of-fold score evaluation.
- Scoring formula comparison.
- Probability calibration evaluation.
- Score distributions.
- Relationship between scoring and clustering.

Generated plots and CSV results are stored in `results/`.

## Limitations

- The labeled dataset is relatively small.
- Real and simulated trajectories exhibit domain shift.
- Joint trajectories cannot directly reveal the object's
  final physical state.
- Cross-domain generalization remains limited.
- Some clusters retain an association with the data domain.
- Terminal stability remains sensitive to domain differences.
- The execution quality score depends strongly on
  classification performance.
- Independent ground-truth quality annotations are unavailable.
- No independent labeled test set has been evaluated.

The three excluded episodes were used to verify inference
functionality, but not to measure predictive accuracy.

## Academic Context

IC-PBL Machine Learning Project

Hanyang University ERICA

Alice M1 Humanoid Robot — Aei Robot