"""Poker44 ML miner entrypoint for pocker_d8 (dragon8, subnet 126).

Loads the trained PCA+MLP union (v2+phasberg) artifact and serves one
calibrated bot-risk score per chunk. Drop-in replacement for the repo's
reference heuristic miner.

Run:
    POKER44_REPO=/root/my_pocker/pocker_d8 python model/poker44_miner.py \
        --netuid 126 --wallet.name dragon --wallet.hotkey dragon8 \
        --subtensor.network finney --axon.port 8104 \
        --blacklist.force_validator_permit
"""

# NOTE: do NOT `from __future__ import annotations` here. bittensor's axon.attach
# introspects the real type of forward()'s `synapse` parameter via issubclass();
# stringized (PEP 563) annotations break that with "issubclass() arg 1 must be a
# class". The reference miner omits the future-import for the same reason.

import os
import sys
import time
from pathlib import Path
from typing import Tuple

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.environ.get("POKER44_REPO", os.path.dirname(MODEL_DIR))
for p in (MODEL_DIR, REPO_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import bittensor as bt

from poker44.base.miner import BaseMinerNeuron
from poker44.utils.model_manifest import (build_local_model_manifest,
                                          evaluate_manifest_compliance,
                                          manifest_digest)
from poker44.validator.synapse import DetectionSynapse

from infer import get_model

# --- synapse-data capture: persist received payloads to /root/126_synapse ---
try:
    if "/root/126_synapse" not in sys.path:
        sys.path.insert(0, "/root/126_synapse")
    from synapse_sink import record_synapse
except Exception:  # capture is optional; never block the miner on it
    def record_synapse(*_a, **_k):
        return None


class MLMiner(BaseMinerNeuron):
    """Reference-compatible miner backed by the trained d8 union model."""

    def __init__(self, config=None):
        super().__init__(config=config)
        self.poker_model = get_model()
        meta = self.poker_model.meta
        self.model_manifest = build_local_model_manifest(
            repo_root=Path(MODEL_DIR),
            implementation_files=[
                Path(MODEL_DIR) / "infer.py",
                Path(MODEL_DIR) / "d8_features.py",
                Path(MODEL_DIR) / "features_v2.py",
                Path(MODEL_DIR) / "poker44_ml" / "features.py",
                Path(MODEL_DIR) / "artifacts" / "model.pkl",
                Path(MODEL_DIR) / "artifacts" / "meta.json",
            ],
            defaults={
                "model_name": os.environ.get("POKER44_MODEL_NAME", "poker44-d8"),
                "model_version": "1.0",
                "framework": "scikit-learn-batchrank-pca-mlp-softvote-union-v2phasberg",
                "license": "MIT",
                "repo_url": os.environ.get(
                    "POKER44_MODEL_REPO_URL",
                    "https://github.com/guten-tag-100/pocker_pri_d8",
                ),
                "notes": (f"Soft-voting PCA+MLP ensemble on the v2+phasberg union "
                          f"(543 features). CV AP={meta['cv_ap']:.4f} "
                          f"reward={meta['cv_reward']:.4f} over {meta['n_dates']} "
                          f"benchmark dates (walk-forward)."),
                # repo is private -> keep open_source false (else the validator's
                # public-repo integrity check fails). Flip via env once public.
                "open_source": os.environ.get(
                    "POKER44_MODEL_OPEN_SOURCE", "false").strip().lower()
                    in {"1", "true", "yes"},
                "inference_mode": "remote",
                "training_data_statement": (
                    "Trained only on the PUBLIC Poker44 benchmark "
                    "(api.poker44.net/api/v1/benchmark). No validator-only data used."),
                "training_data_sources": ["poker44-public-benchmark"],
                "private_data_attestation": (
                    "This model does not train on validator-only evaluation data."),
                "data_attestation": (
                    "Features use only miner-visible behavioral fields; no cards, "
                    "board, outcome, or identifiers are used."),
            },
        )
        self.manifest_compliance = evaluate_manifest_compliance(self.model_manifest)
        bt.logging.info(
            f"\U0001F9E0 Poker44 d8 miner ready | cv_ap={meta['cv_ap']:.4f} "
            f"cv_reward={meta['cv_reward']:.4f} threshold={self.poker_model.threshold:.4f}")
        bt.logging.info(
            f"Manifest transparency: {self.manifest_compliance['status']} "
            f"(missing={self.manifest_compliance['missing_fields']}) "
            f"digest={manifest_digest(self.model_manifest)}")

    async def forward(self, synapse: DetectionSynapse) -> DetectionSynapse:
        chunks = synapse.chunks or []
        try:
            scores = self.poker_model.score_chunks(chunks)
        except Exception as exc:  # never crash on a malformed request
            bt.logging.warning(f"scoring failed ({exc}); falling back to 0.5")
            scores = [0.5] * len(chunks)
        synapse.risk_scores = scores
        synapse.predictions = [s >= 0.5 for s in scores]
        synapse.model_manifest = dict(self.model_manifest)
        bt.logging.info(f"Scored {len(chunks)} chunks | "
                        f"bots={sum(p for p in synapse.predictions)} "
                        f"mean={sum(scores)/max(len(scores),1):.3f}")
        record_synapse(synapse, miner="d8")
        return synapse

    async def blacklist(self, synapse: DetectionSynapse) -> Tuple[bool, str]:
        return self.common_blacklist(synapse)

    async def priority(self, synapse: DetectionSynapse) -> float:
        return self.caller_priority(synapse)


if __name__ == "__main__":
    with MLMiner() as miner:
        bt.logging.info("Poker44 d8 miner running...")
        while True:
            try:
                bt.logging.info(
                    f"UID {miner.uid} | incentive {miner.metagraph.I[miner.uid]:.6f}")
            except Exception:
                pass
            time.sleep(5 * 60)
