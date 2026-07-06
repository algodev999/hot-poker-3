"""pocker_d8 (dragon8) — PCA + neural-net (MLP) ensemble on the v2+phasberg UNION features.
WALK-FORWARD validated under the 2026-06-26 reward (0.75*AP + 0.25*recall@fpr<=0.05).

The fleet (d0-d7) saturates the strong-TREE space across both feature sets: every strong tree
collides ~0.96-0.99 with some sibling (XGB->d7, ExtraTrees->d3, ...). d8 escapes by being a
different MODEL FAMILY entirely — a neural net — which decorrelates from all of them (max corr
~0.88). 'Powerful fine-tuning' done safely: PCA(50) (dimensionality reduction = strong
anti-overfit) -> a small L2-regularized MLP with early stopping; a 3-seed ensemble for
stability. Distinct, generalising (honest walk-forward), and not the weak pure-linear
fallback. Native sklearn pipeline; serve = d8 self-contained infer (union_features).

2026-07-05 — WITHIN-BATCH RANK inputs (live-saturation fix). Live validator batches are
severely OOD vs the benchmark (27% of feature values outside the train min/max; train-constant
features like player_count take new values live). Under StandardScaler that catapulted every
live chunk to PCA-norm ~361 vs train max ~90, saturating the MLP at p~1e-7 — the served
ranking was pure noise (R4 crash to 0.112 on UID 79). Fix: every feature is rank-transformed
WITHIN the incoming batch (train: within each source_date) to [0,1], then QuantileTransformer
-> PCA -> MLP. Ranks make the serve-time marginals match training BY CONSTRUCTION (uniform),
so no covariate shift can saturate the net; batch-relative features also match the reward,
which is computed within-batch (AP + recall@fpr). Walk-forward: reward 0.784 vs 0.659 for the
StandardScaler pipeline on the same folds. infer.py mirrors the transform when meta has
input_transform == "per_batch_rank".
"""
from __future__ import annotations
import json, os, sys, time, pickle
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, "/root/my_pocker/pocker_d8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poker44.validator.payload_view import prepare_hand_for_miner  # noqa
from dataset import load_examples  # noqa
from evaluate import fpr_target_threshold  # noqa
from d8_features import union_features  # noqa
from reward_fn import reward  # noqa

ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")
TARGET_FPR = 0.04
WF = int(os.environ.get("POKER44_WF_POINTS", "8"))


def sanitize_chunk(hands):
    out = []
    for h in hands:
        try: out.append(prepare_hand_for_miner(h))
        except Exception: out.append(h)
    return out


def build_matrix(examples, cols=None):
    rows = [union_features(sanitize_chunk(e.hands)) for e in examples]
    X = pd.DataFrame(rows).fillna(0.0)
    if cols is None: cols = sorted(X.columns)
    return X.reindex(columns=cols, fill_value=0.0), cols


def batch_rank(M: np.ndarray) -> np.ndarray:
    """Rank each feature within the batch -> [0,1]. Serve applies the same per query batch."""
    return np.apply_along_axis(lambda c: rankdata(c, method="average") / len(c), 0, M)


def per_date_rank(X: np.ndarray, y: np.ndarray, dates: np.ndarray, mask: np.ndarray):
    """Training analogue of the serve-time batch: rank within each source_date."""
    Xs, ys = [], []
    for d in sorted(set(dates.tolist())):
        sel = mask & (dates == d)
        if sel.any():
            Xs.append(batch_rank(X[sel])); ys.append(y[sel])
    return np.vstack(Xs), np.concatenate(ys)


def make_model():
    return VotingClassifier([
        (f"mlp{i}", Pipeline([
            ("sc", QuantileTransformer(n_quantiles=200, output_distribution="normal",
                                       subsample=100000, random_state=0)),
            ("pca", PCA(n_components=50, random_state=0)),
            ("mlp", MLPClassifier(hidden_layer_sizes=(64,), alpha=2.0, max_iter=700,
                                  early_stopping=True, validation_fraction=0.15,
                                  n_iter_no_change=15, random_state=i)),
        ])) for i in range(3)], voting="soft", n_jobs=1)


if __name__ == "__main__":
    os.makedirs(ART, exist_ok=True); t0 = time.time()
    # data_cache is a symlink to the SHARED train_data, which includes the human-aug
    # file (sourceDate 2026-01-01). Aug measurably hurt d8 -> exclude it entirely.
    ex = [e for e in load_examples() if e.source_date != "2026-01-01"]
    X, cols = build_matrix(ex); Xv = X.values
    y = np.array([e.label for e in ex]); dates = np.array([e.source_date for e in ex])
    ud = sorted(set(dates))
    print(f"d8 PCA+MLP(sanitized): {Xv.shape[0]} chunks, {Xv.shape[1]} union feats, {len(ud)} dates  ({time.time()-t0:.0f}s)", flush=True)
    oof = np.full(len(y), np.nan)
    for td in ud[-WF:]:
        tr = dates < td; te = dates == td
        if tr.sum() < 60 or len(set(y[tr])) < 2: continue
        Xtr, ytr = per_date_rank(Xv, y, dates, tr)
        oof[te] = make_model().fit(Xtr, ytr).predict_proba(batch_rank(Xv[te]))[:, 1]
    m = ~np.isnan(oof); cv_ap = float(average_precision_score(y[m], oof[m])); rew, res = reward(oof[m], y[m])
    print(f"WALK-FORWARD[new reward]: cv_ap={cv_ap:.4f} reward={rew:.4f} recall@fpr0.05={res['bot_recall']:.4f} fpr={res['fpr']:.4f} (n={int(m.sum())})  ({time.time()-t0:.0f}s)", flush=True)
    dt = fpr_target_threshold(oof[m][y[m] == 0], TARGET_FPR)
    Xf, yf = per_date_rank(Xv, y, dates, np.ones(len(y), bool))
    model = make_model().fit(Xf, yf)
    pickle.dump(model, open(os.path.join(ART, "model.pkl"), "wb"))
    meta = {"feature_version": "union_v2_phasberg", "trained_on": "sanitized", "feature_order": cols,
            "input_transform": "per_batch_rank",
            "deploy_threshold": float(dt), "target_fpr": TARGET_FPR,
            "model": "d8 PCA+MLP: VotingClassifier(soft) of 3 [batch-rank->Quantile->PCA(50)->MLP(64)] on v2+phasberg union [walk-forward]",
            "cv_ap": cv_ap, "cv_auc": float(roc_auc_score(y[m], oof[m])), "cv_reward": float(rew),
            "cv_fpr": float(res["fpr"]), "cv_recall": float(res["bot_recall"]),
            "validation": "walk-forward (train past -> test next unseen date)",
            "reward_formula": "0.75*AP + 0.25*recall@fpr<=0.05 (official 2026-06-26)",
            "n_train": int(Xv.shape[0]), "n_features": int(Xv.shape[1]), "n_dates": int(len(ud)),
            "benchmark_releases": sorted(set(dates.tolist()))}
    json.dump(meta, open(os.path.join(ART, "meta.json"), "w"), indent=2)
    print(f"saved d8 -> model.pkl + meta.json | cv_ap={cv_ap:.4f} cv_reward={rew:.4f}", flush=True)
