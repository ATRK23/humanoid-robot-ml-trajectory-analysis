import pandas as pd
import numpy as np

ARM_JOINTS = ['sh_p', 'sh_r', 'sh_y', 'el_p', 'wr_y', 'wr_p', 'wr_r']
HAND_JOINTS = ['thumb', 'thumb_aux', 'index', 'middle', 'ring', 'pinky']
JOINTS = ARM_JOINTS + HAND_JOINTS


def harmonize_columns(df):
    """Rename Real observation columns to the Simulation format."""
    mapping = {}
    hand_mapping = {
        'thumb_p': 'thumb',
        'thumb_y': 'thumb_aux',
        'index': 'index',
        'middle': 'middle',
        'ring': 'ring',
        'pinky': 'pinky',
    }
    for short, side in [('l', 'left'), ('r', 'right')]:
        for joint in ARM_JOINTS:
            mapping[f'state.{short}_{joint}'] = f'observation.state.{short}_{joint}'
        for old, new in hand_mapping.items():
            mapping[f'state.{short}_hand_{old}'] = f'observation.state.{side}_{new}'
    return df.rename(columns=mapping)


def arm_columns(short, side):
    """Return the 13 observation columns for one side, in a common order."""
    return ([f'observation.state.{short}_{j}' for j in ARM_JOINTS]
            + [f'observation.state.{side}_{j}' for j in HAND_JOINTS])

def load_active_trajectory(csv_path):
    """Preprocess one labeled or unlabeled CSV, without knowing its domain."""
    df = harmonize_columns(pd.read_csv(csv_path))
    left_cols = arm_columns('l', 'left')
    right_cols = arm_columns('r', 'right')
    required = ['timestamp'] + left_cols + right_cols
    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(f'Missing columns in {csv_path}: {missing}')

    if df.columns.duplicated().any():
        raise ValueError(f'Duplicate column names in {csv_path}')
    df = df[required].apply(pd.to_numeric, errors='raise')
    df = df.sort_values('timestamp').reset_index(drop=True)

    if len(df) < 4:
        raise ValueError(f'At least 4 samples required in {csv_path}')

    if not np.isfinite(df.to_numpy()).all():
        raise ValueError(f'Invalid or missing data in {csv_path}')
    if (df['timestamp'].diff().dropna() <= 0).any():
        raise ValueError(f'Duplicate timestamps in {csv_path}')

    # Select the active arm using the range of its seven arm joints.
    left = df[left_cols].copy()
    right = df[right_cols].copy()
    left.columns = JOINTS
    right.columns = JOINTS
    left_motion = (left[ARM_JOINTS].max() - left[ARM_JOINTS].min()).sum()
    right_motion = (right[ARM_JOINTS].max() - right[ARM_JOINTS].min()).sum()
    if left_motion >= right_motion:
        trajectory, active_arm = left, 'left'
    else:
        trajectory, active_arm = right, 'right'

    time = df["timestamp"].to_numpy()
    duration = time[-1] - time[0]

    trajectory.index = time - time[0]
    trajectory.index.name = "time_seconds"

    return trajectory, active_arm, duration


def resample_trajectory(trajectory, n_points=300):
    """Resample an active-arm trajectory along relative time."""

    time = trajectory.index.to_numpy()
    relative_time = time / time[-1]

    new_time = np.linspace(0, 1, n_points)

    resampled = pd.DataFrame(index=new_time)
    resampled.index.name = "relative_time"

    for joint in JOINTS:
        resampled[joint] = np.interp(
            new_time,
            relative_time,
            trajectory[joint]
        )

    return resampled


def preprocess_episode(csv_path, n_points=300):
    """Preprocess an episode for classification and clustering."""

    trajectory, active_arm, duration = load_active_trajectory(
        csv_path
    )

    resampled = resample_trajectory(trajectory, n_points)

    return resampled, active_arm, duration