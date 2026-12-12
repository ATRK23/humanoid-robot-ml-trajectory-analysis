from __future__ import annotations
import argparse
import re
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

WEIGHTS = {"p_success": 0.85, "smoothness": 0.06, "path_economy": 0.04, "terminal_stability": 0.05}
L2_PENALTY = 10.0
N_FOLDS = 5
SEED = 2026
GRID = np.linspace(0.0, 1.0, 10)


def episode_id(path: Path) -> int | None:
    m = re.search(r"(\d+)", path.stem)
    return int(m.group(1)) if m else None


def load_episode(path: Path, label: str | None = None) -> dict[str, Any]:
    df = pd.read_csv(path).sort_values("frame_index").reset_index(drop=True)
    state_cols = [c for c in df.columns if c.startswith("state.")]
    if not state_cols:
        raise ValueError(f"No state.* joint columns in {path}")
    if "timestamp" in df.columns:
        times = pd.to_numeric(df["timestamp"], errors="coerce").to_numpy(float)
        if not np.isfinite(times).all():
            times = np.arange(len(df), dtype=float) / 30.0
    elif "frame_index" in df.columns:
        times = pd.to_numeric(df["frame_index"], errors="coerce").to_numpy(float) / 30.0
    else:
        times = np.arange(len(df), dtype=float) / 30.0
    state = df[state_cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    valid = np.isfinite(times) & np.isfinite(state).all(axis=1)
    state, times = state[valid], times[valid]
    if len(state) < 4:
        raise ValueError(f"Episode has fewer than 4 valid rows: {path}")
    span = float(times[-1] - times[0])
    phase = (times - times[0]) / span if span > 0 else np.linspace(0.0, 1.0, len(times))
    profile = np.concatenate([np.interp(GRID, phase, state[:, j]) for j in range(state.shape[1])])
    eid = episode_id(path)
    return {"id": eid, "path": path, "label": label, "state_cols": state_cols,
            "state": state, "times": times, "profile": profile}


def load_labeled(train_root: Path, relabel_fail_ids: set[int]) -> list[dict[str, Any]]:
    episodes = []
    dirs = {"success": train_root / "success", "fail": train_root / "fail"}
    for folder_label, directory in dirs.items():
        if not directory.is_dir():
            raise FileNotFoundError(f"Expected labeled folder: {directory}")
        for path in sorted(directory.glob("*.csv")):
            eid = episode_id(path)
            label = "fail" if eid in relabel_fail_ids else folder_label
            episodes.append(load_episode(path, label))
    if len(episodes) < N_FOLDS:
        raise ValueError(f"Need at least {N_FOLDS} labeled CSV files; found {len(episodes)}")
    cols = episodes[0]["state_cols"]
    if any(e["state_cols"] != cols for e in episodes):
        raise ValueError("Training CSV files do not share the same state.* columns")
    return episodes


def joint_ranges(episodes: list[dict[str, Any]]) -> np.ndarray:
    pooled = np.concatenate([e["state"] for e in episodes], axis=0)
    return np.maximum(np.quantile(pooled, .95, axis=0) - np.quantile(pooled, .05, axis=0), 1e-6)


def raw_motion_metrics(episode: dict[str, Any], ranges: np.ndarray) -> dict[str, float]:
    cols = episode["state_cols"]
    arm_idx = np.array([i for i, c in enumerate(cols) if "_hand_" not in c], dtype=int)
    if not len(arm_idx):
        raise ValueError("No arm state columns found")
    q = episode["state"][:, arm_idx]
    r = ranges[arm_idx]
    t = episode["times"]
    dt = float(np.median(np.diff(t)))
    dt = dt if dt > 0 else 1.0 / 30.0
    jerk = np.diff(q, n=3, axis=0) / (dt ** 3)
    jerk_rms = float(np.sqrt(np.mean((jerk / r) ** 2)))
    velocity = np.diff(q, axis=0) / np.diff(t)[:, None]
    terminal_mask = t[1:] >= t[-1] - .5
    terminal_v = float(np.sqrt(np.mean((velocity[terminal_mask] / r) ** 2))) if terminal_mask.any() else 0.0
    path = float(np.sum(np.abs(np.diff(q, axis=0)) / r))
    return {"arm_jerk_rms_norm": jerk_rms,
            "arm_path_norm": path,
            "terminal_velocity_rms_norm": terminal_v}


def low_is_good(train_values: np.ndarray, eval_values: np.ndarray) -> np.ndarray:
    lo, hi = np.quantile(train_values, [.05, .95])
    if hi - lo < 1e-12:
        return np.full(len(eval_values), .5)
    return 1.0 - np.clip((eval_values - lo) / (hi - lo), 0.0, 1.0)


def quality_components(train_eps: list[dict[str, Any]], eval_eps: list[dict[str, Any]]) -> tuple[list[dict[str, float]], np.ndarray]:
    ranges = joint_ranges(train_eps)
    train_m = [raw_motion_metrics(e, ranges) for e in train_eps]
    eval_m = [raw_motion_metrics(e, ranges) for e in eval_eps]
    train_jerk = np.array([m["arm_jerk_rms_norm"] for m in train_m])
    eval_jerk = np.array([m["arm_jerk_rms_norm"] for m in eval_m])
    train_term = np.array([m["terminal_velocity_rms_norm"] for m in train_m])
    eval_term = np.array([m["terminal_velocity_rms_norm"] for m in eval_m])
    train_path = np.array([m["arm_path_norm"] for m in train_m])
    eval_path = np.array([m["arm_path_norm"] for m in eval_m])
    success_paths = [m["arm_path_norm"] for e, m in zip(train_eps, train_m) if e["label"] == "success"]
    path_ref = float(np.median(success_paths)) if success_paths else float(np.median(train_path))
    train_deviation = np.abs(train_path - path_ref)
    eval_deviation = np.abs(eval_path - path_ref)
    d95 = float(np.quantile(train_deviation, .95))
    if d95 < 1e-12:
        economy = np.where(eval_deviation < 1e-12, 1.0, 0.0)
    else:
        economy = 1.0 - np.clip(eval_deviation / d95, 0.0, 1.0)
    smooth = low_is_good(train_jerk, eval_jerk)
    terminal = low_is_good(train_term, eval_term)
    return eval_m, np.column_stack([smooth, economy, terminal])


def fit_logistic(x_train: np.ndarray, y_train: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x_train.mean(axis=0)
    sd = x_train.std(axis=0)
    sd[sd < 1e-9] = 1.0
    z = np.column_stack([np.ones(len(x_train)), (x_train - mean) / sd])
    penalty = np.r_[0.0, np.ones(z.shape[1] - 1)] * L2_PENALTY
    w = np.zeros(z.shape[1])
    lipschitz = np.linalg.norm(z, 2) ** 2 / (4.0 * len(y_train)) + L2_PENALTY
    step = 1.0 / max(lipschitz, 1e-8)
    for _ in range(5000):
        p = 1.0 / (1.0 + np.exp(-np.clip(z @ w, -30, 30)))
        grad = z.T @ (p - y_train) / len(y_train) + penalty * w
        new_w = w - step * grad
        if np.linalg.norm(new_w - w) < 1e-8:
            w = new_w
            break
        w = new_w
    return mean, sd, w


def predict_logistic(x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray) -> np.ndarray:
    mean, sd, w = fit_logistic(x_train, y_train)
    z = np.column_stack([np.ones(len(x_eval)), (x_eval - mean) / sd])
    return 1.0 / (1.0 + np.exp(-np.clip(z @ w, -30, 30)))


def stratified_folds(y: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    folds = np.zeros(len(y), dtype=int)
    for cls in (0, 1):
        idx = np.where(y == cls)[0].copy()
        rng.shuffle(idx)
        folds[idx] = np.arange(len(idx)) % N_FOLDS
    return folds


def auc(y: np.ndarray, score: np.ndarray) -> float:
    pos, neg = score[y == 1], score[y == 0]
    return float((pos[:, None] > neg).mean() + .5 * (pos[:, None] == neg).mean())


def compose_rows(episodes: list[dict[str, Any]], p: np.ndarray, metrics: list[dict[str, float]], q: np.ndarray,
                 mode: str, folds: np.ndarray | None = None) -> pd.DataFrame:
    rows=[]
    for i,e in enumerate(episodes):
        s, econ, term = q[i]
        score=100*(WEIGHTS["p_success"]*p[i]+WEIGHTS["smoothness"]*s+WEIGHTS["path_economy"]*econ+WEIGHTS["terminal_stability"]*term)
        rows.append({"episode_id":e["id"],"file":e["path"].name,"repo_label":e.get("repo_label",e.get("label")),
                     "label_used_for_training":e.get("label"),"score_mode":mode,
                     "cv_fold":None if folds is None else int(folds[i]),
                     "p_success":p[i],"smoothness_score":s,"path_economy_score":econ,
                     "terminal_stability_score":term,**metrics[i],"score_0_100":score})
    return pd.DataFrame(rows).sort_values("episode_id",na_position="last").reset_index(drop=True)


def score_oof(episodes: list[dict[str, Any]]) -> tuple[pd.DataFrame, dict[str, float]]:
    y=np.array([1 if e["label"]=="success" else 0 for e in episodes],dtype=int)
    x=np.stack([e["profile"] for e in episodes]); folds=stratified_folds(y)
    p=np.zeros(len(y)); q=np.zeros((len(y),3)); metric_list=[{} for _ in episodes]
    for k in range(N_FOLDS):
        tr=np.where(folds!=k)[0]; te=np.where(folds==k)[0]
        p[te]=predict_logistic(x[tr],y[tr],x[te])
        m,qq=quality_components([episodes[i] for i in tr],[episodes[i] for i in te])
        q[te]=qq
        for i,mi in zip(te,m): metric_list[i]=mi
    scores=compose_rows(episodes,p,metric_list,q,"5-fold OOF",folds)
    ypred=(p>=.5).astype(int)
    score_y=(scores["label_used_for_training"]=="success").to_numpy(dtype=int)
    score_values=scores["score_0_100"].to_numpy()
    summary={"n":len(y),"n_success":int(y.sum()),"n_fail":int((1-y).sum()),
             "probability_auc":auc(y,p),"probability_accuracy_at_0_5":float((ypred==y).mean()),
             "score_auc":auc(score_y,score_values),
             "success_mean_score":float(scores.loc[scores["label_used_for_training"]=="success","score_0_100"].mean()),
             "fail_mean_score":float(scores.loc[scores["label_used_for_training"]=="fail","score_0_100"].mean())}
    return scores,summary


def score_unlabeled(train_eps: list[dict[str, Any]], test_paths: list[Path]) -> pd.DataFrame:
    y=np.array([1 if e["label"]=="success" else 0 for e in train_eps],dtype=int)
    x=np.stack([e["profile"] for e in train_eps])
    tests=[load_episode(p) for p in test_paths]
    if not tests: return pd.DataFrame()
    cols=train_eps[0]["state_cols"]
    if any(e["state_cols"]!=cols for e in tests):
        raise ValueError("Test CSV state.* columns differ from the labeled training columns")
    xt=np.stack([e["profile"] for e in tests])
    p=predict_logistic(x,y,xt)
    metrics,q=quality_components(train_eps,tests)
    return compose_rows(tests,p,metrics,q,"train-on-all labeled data")


def main() -> None:
    ap=argparse.ArgumentParser(description="Compute trajectory-aware episode scores.")
    ap.add_argument("--train-root",required=True,type=Path,help="Folder containing success/ and fail/ CSV folders")
    ap.add_argument("--test-root",type=Path,default=None,help="Optional folder of unlabeled test CSV files; searched recursively")
    ap.add_argument("--out",required=True,type=Path,help="Output CSV path")
    ap.add_argument("--relabel-fail-ids",default="41",help="Comma-separated episode IDs to treat as failures; default: 41")
    args=ap.parse_args()
    relabel={int(x.strip()) for x in args.relabel_fail_ids.split(',') if x.strip()}
    train=load_labeled(args.train_root,relabel)
    # Preserve original folder labels to make any manual annotation correction auditable.
    for e in train:
        e["repo_label"]=e["path"].parent.name
    args.out.parent.mkdir(parents=True,exist_ok=True)
    if args.test_root is None:
        result,summary=score_oof(train)
        result.to_csv(args.out,index=False,encoding="utf-8-sig")
        print("Scored labeled episodes with out-of-fold probabilities:")
        for k,v in summary.items(): print(f"{k}: {v:.4f}" if isinstance(v,float) else f"{k}: {v}")
    else:
        test_paths=sorted(args.test_root.rglob("*.csv"))
        result=score_unlabeled(train,test_paths)
        result.to_csv(args.out,index=False,encoding="utf-8-sig")
        print(f"Scored {len(result)} unlabeled test episodes using all {len(train)} labeled episodes.")
    print(f"Saved: {args.out}")

if __name__=="__main__": main()
