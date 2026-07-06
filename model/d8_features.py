"""Union feature extractor for pocker_d8 (dragon8) — reconstructs train==serve.

d8 = a soft-voting PCA+MLP ensemble on the UNION of phasberg (schema) + v2
features (543 dims).  ``union_features(chunk)`` reproduces EXACTLY the
``feature_order`` stored in ``artifacts/meta.json``:

  * "ph_" + <chunk_features(chunk) key>       -> 293 phasberg-schema features
  * "v2_" + <extract_features_v2(chunk) key>   -> 250 v2 features

Verified against meta.json: 293 + 250 = 543 columns, 0 missing.  The prefixing
and the ``hand_count`` override mirror the sibling ``d0_features.phasberg_dict``
(the same union the d0 miner trains/serves), so feature extraction matches the
one that produced ``model.pkl``.
"""
from __future__ import annotations

from typing import Any, Dict, List

from features_v2 import extract_features_v2
from poker44_ml.features import chunk_features


def union_features(chunk: List[Dict[str, Any]]) -> Dict[str, float]:
    chunk = chunk or []
    ph = chunk_features(chunk)
    ph["hand_count"] = float(len(chunk))
    v2 = extract_features_v2(chunk)
    out: Dict[str, float] = {}
    for key, value in ph.items():
        out["ph_" + key] = value
    for key, value in v2.items():
        out["v2_" + key] = value
    return out
