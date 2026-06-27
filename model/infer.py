"""Self-contained inference for pocker_d8 (dragon8).

d8 = a recency-weighted XGBoost vote on the UNION of v2 + phasberg features (543), a
feature space no sibling occupies. Loads model.pkl + meta.json and turns a list of chunks
into one risk_score each. Feature extraction (d8_features.union_features) MUST match training.
"""
from __future__ import annotations

import json
import os
import pickle
from typing import Any, Dict, List

import numpy as np

from d8_features import union_features

_ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")
_MAX_POS_FRAC = float(os.environ.get("POKER44_MAX_POS_FRAC", "0.15"))


def _apply_batch_safety_budget(scores: np.ndarray, max_frac: float) -> np.ndarray:
    s = np.asarray(scores, dtype=float)
    n = s.size
    if n == 0 or max_frac >= 1.0:
        return s
    k = int(np.floor(max_frac * n))
    order = np.argsort(-s, kind="stable")
    allowed = {int(i) for i in order[:k] if s[i] >= 0.5}
    out = s.copy()
    squeeze = [int(i) for i in order if int(i) not in allowed]
    m = len(squeeze)
    for rank, idx in enumerate(squeeze):
        out[idx] = 0.499 * (1.0 - rank / max(m - 1, 1))
    return np.clip(out, 0.0, 1.0)


def _remap_to_threshold(p: np.ndarray, t: float) -> np.ndarray:
    t = float(min(max(t, 1e-6), 1 - 1e-6))
    out = np.where(p >= t, 0.5 + 0.5 * (p - t) / (1 - t), 0.5 * p / t)
    return np.clip(out, 0.0, 1.0)


class Poker44Model:
    def __init__(self, art_dir: str = _ART):
        with open(os.path.join(art_dir, "model.pkl"), "rb") as fh:
            self.model = pickle.load(fh)
        with open(os.path.join(art_dir, "meta.json")) as fh:
            self.meta = json.load(fh)
        self.cols: List[str] = self.meta["feature_order"]
        self.threshold: float = self.meta["deploy_threshold"]

    def _vectorize(self, chunk: List[Dict[str, Any]]) -> np.ndarray:
        feats = union_features(chunk or [])
        return np.array([float(feats.get(c, 0.0)) for c in self.cols], dtype=float)

    def score_chunks(self, chunks: List[List[Dict[str, Any]]]) -> List[float]:
        if not chunks:
            return []
        X = np.vstack([self._vectorize(c) for c in chunks])
        p = self.model.predict_proba(X)[:, 1]
        scores = _remap_to_threshold(p, self.threshold)
        scores = _apply_batch_safety_budget(scores, _MAX_POS_FRAC)
        out = []
        for chunk, s in zip(chunks, scores):
            out.append(0.1 if not chunk else round(float(s), 6))
        return out


_SINGLETON: Poker44Model | None = None


def get_model() -> Poker44Model:
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = Poker44Model()
    return _SINGLETON


if __name__ == "__main__":
    from dataset import load_examples
    ex = load_examples()
    m = get_model()
    scores = m.score_chunks([e.hands for e in ex[:12]])
    print(f"threshold={m.threshold:.4f} cv_ap={m.meta['cv_ap']:.4f} cv_reward={m.meta['cv_reward']:.4f}")
    print("scores:", [round(s, 3) for s in scores])
