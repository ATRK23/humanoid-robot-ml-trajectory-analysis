import numpy as np

from scipy.ndimage import gaussian_filter1d
from src.preprocess import ARM_JOINTS


SCORING_FREQUENCY = 5.0
SMOOTHING_SIGMA = 0.15
TERMINAL_WINDOW = 0.5

MOTION_FEATURES = [
    "arm_jerk_rms",
    "arm_path_length",
    "terminal_velocity_rms"
]


def prepare_motion(trajectory, frequency=SCORING_FREQUENCY):
    """Smooth and resample the active arm in physical time."""

    time = trajectory.index.to_numpy(dtype=float)
    values = trajectory[ARM_JOINTS].to_numpy(dtype=float)

    duration = time[-1]

    # Intermediate temporal grid
    n_points = max(2, int(np.ceil(duration * 30)) + 1)

    fine_time = np.linspace(0, duration, n_points)

    fine_values = np.column_stack([
        np.interp(fine_time, time, joint)
        for joint in values.T
    ])

    # Common Gaussian smoothing in physical time
    dt = fine_time[1] - fine_time[0]

    fine_values = gaussian_filter1d(
        fine_values,
        sigma=SMOOTHING_SIGMA / dt,
        axis=0,
        mode="nearest"
    )

    # Common sampling frequency
    n_intervals = max(3, int(round(duration * frequency)))

    new_time = np.linspace(
        0, duration, n_intervals + 1
    )

    new_values = np.column_stack([
        np.interp(new_time, fine_time, joint)
        for joint in fine_values.T
    ])

    return new_time, new_values


def fit_joint_ranges(motions):
    """Estimate robust joint ranges from training episodes."""

    episode_ranges = [
        np.quantile(values, 0.95, axis=0)
        - np.quantile(values, 0.05, axis=0)
        for _, values in motions
    ]

    ranges = np.median(episode_ranges, axis=0)

    return np.maximum(ranges, 1e-6)


def extract_motion_metrics(motion, ranges):
    """Compute normalized physical movement costs."""

    time, values = motion

    # Normalize each joint by its training range
    q = values / ranges

    dt = np.median(np.diff(time))
    displacement = np.diff(q, axis=0)

    # Smoothness: third derivative of joint position
    jerk = np.diff(q, n=3, axis=0) / dt**3

    jerk_rms = np.sqrt(
        np.mean(jerk**2)
    )

    # Path length
    path_length = np.abs(displacement).sum()

    # Terminal velocity
    velocity = displacement / np.diff(time)[:, None]

    terminal_start = time[-1] - TERMINAL_WINDOW

    overlap = np.clip(
        time[1:] - np.maximum(time[:-1], terminal_start),
        0,
        None
    )

    terminal_rms = np.sqrt(
        np.average(
            np.mean(velocity**2, axis=1),
            weights=overlap
        )
    )

    duration = time[-1] - time[0]

    dimensionless_jerk = (
        jerk_rms * duration**3
        / max(path_length, 1e-8)
    )

    return {
        "arm_jerk_rms": float(jerk_rms),
        "arm_path_length": float(path_length),
        "terminal_velocity_rms": float(terminal_rms),
        "dimensionless_jerk": float(dimensionless_jerk)
    }
    

WEIGHTS = (0.85, 0.06, 0.04, 0.05)


def fit_score_reference(
    motions,
    labels,
    smoothness_key="dimensionless_jerk"
):
    """Learn scoring references from training episodes."""

    ranges = fit_joint_ranges(motions)

    metrics = [
        extract_motion_metrics(motion, ranges)
        for motion in motions
    ]

    jerk = np.array([
        m[smoothness_key] for m in metrics
    ])

    paths = np.array([
        m["arm_path_length"] for m in metrics
    ])

    terminal = np.array([
        m["terminal_velocity_rms"] for m in metrics
    ])

    labels = np.asarray(labels)

    if labels.shape != paths.shape:
        raise ValueError("One label required per training motion.")

    # Reference path length among successful episodes
    successful_paths = paths[labels == 1]

    if successful_paths.size == 0:
        raise ValueError("Scoring requires successful training episodes.")

    path_ref = float(np.median(successful_paths))

    deviations = np.abs(paths - path_ref)

    return {
        "joint_ranges": ranges,
        "smoothness_key": smoothness_key,
        "jerk_bounds": np.quantile(jerk, [0.05, 0.95]),
        "terminal_bounds": np.quantile(terminal, [0.05, 0.95]),
        "path_reference": path_ref,
        "path_deviation_bound": float(
            np.quantile(deviations, 0.95)
        )
    }


def inverse_normalize(value, bounds):
    """Convert a lower-is-better cost to a score."""

    low, high = bounds

    if high - low < 1e-12:
        return 0.5

    return float(
        1 - np.clip(
            (value - low) / (high - low),
            0, 1
        )
    )


def compute_score(motion, probability, reference):
    """Compute the trajectory-aware quality score."""
    
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Success probability must be between 0 and 1.")

    metrics = extract_motion_metrics(
        motion,
        reference["joint_ranges"]
    )

    smoothness = inverse_normalize(
        metrics[reference["smoothness_key"]],
        reference["jerk_bounds"]
    )

    stability = inverse_normalize(
        metrics["terminal_velocity_rms"],
        reference["terminal_bounds"]
    )

    deviation = abs(
        metrics["arm_path_length"]
        - reference["path_reference"]
    )

    bound = reference["path_deviation_bound"]

    economy = (
        0.5 if bound < 1e-12
        else float(1 - np.clip(deviation / bound, 0, 1))
    )

    components = np.array([
        probability,
        smoothness,
        economy,
        stability
    ])

    score = 100 * np.dot(WEIGHTS, components)

    return {
        "quality_score": float(score),
        "p_success": float(probability),
        "smoothness": smoothness,
        "path_economy": economy,
        "terminal_stability": stability
    }
