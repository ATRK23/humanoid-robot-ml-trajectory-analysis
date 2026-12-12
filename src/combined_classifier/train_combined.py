#!/usr/bin/env python3
"""COMBINED features (CSV + annotation flags). Logistic regression trained on ALL episodes of each dataset (CSV features, 20-80 percentile overlap filter, 50% cutoff).
Honest performance = repeated 5-fold CV with filter + feature selection + tuning redone inside every fold.
python3 -I train_logreg_full.py <dir with csv_features_dataset*.csv>"""
import sys, warnings, json, numpy as np, pandas as pd, joblib
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix
from joblib import Parallel, delayed
warnings.filterwarnings("ignore")
out = sys.argv[1]; VARIANT = sys.argv[2]; THR = 50.0

def overlap_pct(X, y):
    s, f = X[y == 1], X[y == 0]
    lo, hi = np.percentile(s, 20, axis=0), np.percentile(s, 80, axis=0)   # 20th-80th percentile of SUCCESS values
    return 100 * ((f >= lo) & (f <= hi)).mean(axis=0)

class OverlapFilter(BaseEstimator, TransformerMixin):
    def __init__(self, thr=50.0): self.thr = thr
    def fit(self, X, y):
        X = np.asarray(X, float); ov = overlap_pct(X, np.asarray(y)); k = (ov <= self.thr) & (X.std(axis=0) > 0)
        self.overlap_ = ov; self.keep_ = np.where(k)[0] if k.sum() >= 2 else np.argsort(ov)[:2]; return self
    def transform(self, X): return np.asarray(X, float)[:, self.keep_]

def make():
    pipe = make_pipeline(SimpleImputer(strategy="median"), OverlapFilter(THR), StandardScaler(), SelectKBest(f_classif), LogisticRegression(max_iter=3000))
    return GridSearchCV(pipe, {"selectkbest__k": [3, 5, 8, "all"], "logisticregression__C": [0.1, 0.3, 1.0]},
                        cv=StratifiedKFold(4, shuffle=True, random_state=0), scoring="roc_auc", error_score=np.nan)

summary = {}
for ds in ("dataset1", "dataset2"):
    d = pd.read_csv(f"{out}/annotation_plus_csv_features_{ds}.csv"); y = d.meta_label.values
    PFX = {"process": ("t_", "e_", "a_"), "with_outcome_LEAKY": ("t_", "e_", "a_", "x_")}[VARIANT]
    cols = np.array([c for c in d if c.startswith(PFX)]); X = d[cols]
    # ---- honest estimate (no held-out data exists, so cross-validate the WHOLE procedure)
    def one(tr, te):
        m = make().fit(X.iloc[tr], y[tr]); p = m.predict_proba(X.iloc[te])[:, 1]
        return p, te
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=3)
    res = Parallel(n_jobs=-1)(delayed(one)(tr, te) for tr, te in cv.split(X, y))
    aucs = [roc_auc_score(y[te], p) for p, te in res]; accs = [accuracy_score(y[te], p >= .5) for p, te in res]
    # out-of-fold probability per episode (average across the 10 repeats) -> one prediction per episode
    oof = np.zeros(len(d)); cnt = np.zeros(len(d))
    for p, te in res: oof[te] += p; cnt[te] += 1
    oof /= cnt; oofpred = (oof >= .5).astype(int)
    # ---- final model on ALL data
    gs = make().fit(X, y); best = gs.best_estimator_
    ptrain = best.predict_proba(X)[:, 1]; predtrain = (ptrain >= .5).astype(int)
    keep = best.named_steps["overlapfilter"].keep_; sk = best.named_steps["selectkbest"].get_support(); used = cols[keep][sk]
    coef = best.named_steps["logisticregression"].coef_[0]
    ov = best.named_steps["overlapfilter"].overlap_
    pd.DataFrame({"feature": used, "coef_standardised": coef, "odds_ratio_per_sd": np.exp(coef), "overlap_pct": ov[keep][sk].round(1)}
                 ).sort_values("coef_standardised", key=abs, ascending=False).round(4).to_csv(f"{out}/combo_{VARIANT}_logreg_coefficients_{ds}.csv", index=False)
    pd.DataFrame({"feature": cols, "overlap_pct": ov.round(1), "kept_by_filter": [i in set(keep) for i in range(len(cols))]}).sort_values("overlap_pct").to_csv(f"{out}/combo_{VARIANT}_overlap_{ds}.csv", index=False)
    pd.DataFrame({"episode": d.meta_episode, "true": y, "p_success_in_sample": ptrain.round(3), "p_success_out_of_fold": oof.round(3), "pred_out_of_fold": oofpred}).to_csv(f"{out}/combo_{VARIANT}_predictions_{ds}.csv", index=False)
    joblib.dump({"model": best, "features": list(cols), "threshold": 0.5}, f"{out}/combo_{VARIANT}_logreg_model_{ds}.joblib")
    tn, fp, fn, tp = confusion_matrix(y, oofpred, labels=[0, 1]).ravel()
    summary[ds] = dict(n_episodes=len(d), success=int(y.sum()), fail=int((1 - y).sum()), features_total=len(cols), after_overlap_filter=int(len(keep)), features_used=int(len(used)),
        chosen_k=str(gs.best_params_["selectkbest__k"]), chosen_C=gs.best_params_["logisticregression__C"],
        in_sample_auc=round(roc_auc_score(y, ptrain), 3), in_sample_acc=round(accuracy_score(y, predtrain), 3),
        cv_auc_mean=round(float(np.mean(aucs)), 3), cv_auc_sd=round(float(np.std(aucs)), 3), cv_acc_mean=round(float(np.mean(accs)), 3), majority_baseline=round(max(y.mean(), 1 - y.mean()), 3),
        oof_confusion=dict(TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp)), oof_auc=round(roc_auc_score(y, oof), 3), oof_acc=round(accuracy_score(y, oofpred), 3))
    print("\n=====", ds); print(json.dumps(summary[ds], indent=1))
    print(pd.read_csv(f"{out}/combo_{VARIANT}_logreg_coefficients_{ds}.csv").head(12).to_string(index=False))
json.dump(summary, open(f"{out}/combo_{VARIANT}_summary.json", "w"), indent=1)
