import glob
import os
import joblib
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import RobustScaler


def load_dataset(real_dir, sim_dir):
  records = []
  sources = [
      ("real", "success", os.path.join(real_dir, "success", "*.csv")),
      ("real", "fail", os.path.join(real_dir, "fail", "*.csv")),
      ("sim", "success", os.path.join(sim_dir, "data", "success", "*.csv")),
      ("sim", "fail", os.path.join(sim_dir, "data", "fail", "*.csv")),
  ]
  for domain, label_str, pattern in sources:
    for path in sorted(glob.glob(pattern)):
      df = pd.read_csv(path)
      feats = extract_episode_features(df)  # Returns dict of domain-invariant features
      feats["episode_id"] = os.path.basename(path)
      feats["domain"] = domain
      feats["label"] = 1 if label_str == "success" else 0
      feats["strat_key"] = f"{domain}_{label_str}"
      records.append(feats)
  return pd.DataFrame(records)


# 1. Build unified feature table
dataset_df = load_dataset("real_data_edited", "sim_data_edited")
meta_cols = ["episode_id", "domain", "label", "strat_key"]
feature_cols = [c for c in dataset_df.columns if c not in meta_cols]

X = dataset_df[feature_cols]
y = dataset_df["label"]

# 2. Automatic stratified split across both domain and outcome
X_train, X_test, y_train, y_test, meta_train, meta_test = train_test_split(
    X,
    y,
    dataset_df[meta_cols],
    test_size=0.2,
    stratify=dataset_df["strat_key"],
    random_state=42,
)

# 3. Fit scaler ONLY on X_train to prevent data leakage (RobustScaler handles Real/Sim outliers)
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save artifacts for your single Demo Day executable
joblib.dump({"scaler": scaler, "feature_cols": feature_cols}, "preprocess_pipeline.joblib")

#%%

ARM_JOINTS = ["sh_p", "sh_r", "sh_y", "el_p", "wr_y", "wr_p", "wr_r"]
HAND_JOINTS = ["thumb", "thumb_aux", "index", "middle", "ring", "pinky"]


def normalize_schema(df: pd.DataFrame) -> tuple[np.ndarray, dict[str, np.ndarray]]:
  """Maps both Real (state.*) and Sim (observation.state.*) CSVs by column name

  into a canonical dictionary of 1D float arrays.
  """
  # Strip prefixes so lookups work regardless of dataset origin
  clean_cols = {
      col.replace("observation.state.", "").replace("state.", ""): col
      for col in df.columns
  }

  # Time axis (30 fps fallback if timestamp column is omitted)
  if "timestamp" in clean_cols:
    t = df[clean_cols["timestamp"]].to_numpy(dtype=float)
    t = t - t[0]
    if len(t) < 2 or t[-1] <= 0:
      t = np.arange(len(df), dtype=float) / 30.0
  else:
    t = np.arange(len(df), dtype=float) / 30.0

  joints = {}
  for side_short, side_full in [("l", "left"), ("r", "right")]:
    # 1. Arm joints (same names in Real and Sim)
    for j in ARM_JOINTS:
      for candidate in (f"{side_short}_{j}", f"{side_full}_{j}"):
        if candidate in clean_cols:
          joints[f"{side_full}_{j}"] = df[clean_cols[candidate]].to_numpy(
              dtype=float
          )
          break

    # 2. Hand joints (handles Real's *_hand_* and thumb_y/thumb_p mapping)
    real_hand_map = {
        "thumb": f"{side_short}_hand_thumb_p",
        "thumb_aux": f"{side_short}_hand_thumb_y",
        "index": f"{side_short}_hand_index",
        "middle": f"{side_short}_hand_middle",
        "ring": f"{side_short}_hand_ring",
        "pinky": f"{side_short}_hand_pinky",
    }
    for j in HAND_JOINTS:
      sim_name = f"{side_full}_{j}"
      real_name = real_hand_map[j]
      if sim_name in clean_cols:
        joints[sim_name] = df[clean_cols[sim_name]].to_numpy(dtype=float)
      elif real_name in clean_cols:
        joints[sim_name] = df[clean_cols[real_name]].to_numpy(dtype=float)

  return t, joints


def _smooth(arr: np.ndarray) -> np.ndarray:
  n = len(arr)
  if n < 7:
    return arr.copy()
  win = min(15, n if n % 2 == 1 else n - 1)
  return savgol_filter(arr, window_length=win, polyorder=2)


def extract_episode_features(df: pd.DataFrame) -> dict[str, float]:
  t, raw = normalize_schema(df)
  dt = np.median(np.diff(t)) if len(t) > 1 else 1.0 / 30.0
  dt = max(dt, 1e-3)

  # Smooth trajectories and isolate raw hardware jitter
  smooth = {k: _smooth(v) for k, v in raw.items()}

  # Detect active vs. passive arm by total joint path length
  left_path = sum(
      np.sum(np.abs(np.diff(smooth[f"left_{j}"]))) for j in ARM_JOINTS
  )
  right_path = sum(
      np.sum(np.abs(np.diff(smooth[f"right_{j}"]))) for j in ARM_JOINTS
  )

  if left_path >= right_path:
    act, pas, sign = "left", "right", 1.0
  else:
    act, pas, sign = (
        "right",
        "left",
        -1.0,
    )  # Mirror yaw/roll so both arms share one frame

  # Canonicalize active arm & hand trajectories
  arm = {
      j: (smooth[f"{act}_{j}"] * (sign if j in ("sh_y", "sh_r", "wr_y", "wr_r") else 1.0))
      for j in ARM_JOINTS
  }
  hand = {
      j: (smooth[f"{act}_{j}"] * (sign if j == "thumb_aux" else 1.0))
      for j in HAND_JOINTS
  }

  # 1. Hardware Jitter (captures Real jitter without corrupting derivatives)
  jitter_rms = np.mean([
      np.sqrt(np.mean((raw[f"{act}_{j}"] - smooth[f"{act}_{j}"]) ** 2))
      for j in ARM_JOINTS
  ])

  # 2. Grasp & Release Phase Detection from finger flexion
  flex_fingers = ["thumb", "index", "middle", "ring", "pinky"]
  grip_curve = np.mean([hand[f] for f in flex_fingers], axis=0)
  g_min, g_max = np.min(grip_curve), np.max(grip_curve)
  g_span = max(g_max - g_min, 1e-4)
  grip_norm = (grip_curve - g_min) / g_span

  closed_mask = grip_norm > 0.5
  transitions = np.diff(closed_mask.astype(int))
  close_events = np.where(transitions == 1)[0]
  open_events = np.where(transitions == -1)[0]

  # Release index: last time fingers open after closing (fallback to 85% of episode)
  valid_opens = [
      idx for idx in open_events if len(close_events) > 0 and idx > close_events[0]
  ]
  rel_idx = valid_opens[-1] if valid_opens else int(0.85 * (len(t) - 1))
  rel_win = slice(max(0, rel_idx - 3), min(len(t), rel_idx + 4))

  # 3. Angular velocities & jerk
  vel = {j: np.gradient(arm[j], dt) for j in ARM_JOINTS}
  acc = {j: np.gradient(vel[j], dt) for j in ARM_JOINTS}
  jerk = {j: np.gradient(acc[j], dt) for j in ARM_JOINTS}

  wr_ang_vel = np.sqrt(
      vel["wr_p"] ** 2 + vel["wr_r"] ** 2 + vel["wr_y"] ** 2
  )
  arm_jerk_rms = np.mean([np.sqrt(np.mean(jerk[j] ** 2)) for j in ARM_JOINTS])

  # 4. Passive arm stability (captures erratic non-task arm movement)
  passive_path = min(left_path, right_path)

  return {
      "duration_sec": float(t[-1]),
      "active_arm_path": float(max(left_path, right_path)),
      "passive_arm_path": float(passive_path),
      "jitter_rms": float(jitter_rms),
      "arm_jerk_rms": float(arm_jerk_rms),
      # Grasp quality features
      "grip_range": float(g_span),
      "regrasp_count": float(max(0, len(close_events) - 1)),
      "grasp_duty_cycle": float(np.mean(closed_mask)),
      # Release stability features (wrist tilt, spin, and drop height proxy)
      "release_wr_p": float(np.mean(arm["wr_p"][rel_win])),
      "release_wr_r": float(np.mean(arm["wr_r"][rel_win])),
      "release_wr_y": float(np.mean(arm["wr_y"][rel_win])),
      "release_wr_ang_vel": float(np.max(wr_ang_vel[rel_win])),
      "release_wr_ang_acc": float(
          np.max(np.abs(np.gradient(wr_ang_vel, dt)[rel_win]))
      ),
      "release_sh_p": float(np.mean(arm["sh_p"][rel_win])),
      "release_el_p": float(np.mean(arm["el_p"][rel_win])),
      # Post-release settle behavior
      "post_release_grip_var": float(np.var(grip_norm[rel_idx:])),
  }
