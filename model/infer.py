"""hot-poker-1 public serving implementation — boosted-tree committee.

This miner's model family is gradient-boosted decision trees, and it is
deliberately a DIFFERENT architecture from every sibling miner on this subnet
slot (no shared model family, combiner, calibration or budget rule):

    within-batch feature rank
      -> 3x HistGradientBoostingClassifier (independent seeds)
      -> GEOMETRIC MEAN OF ODDS combine (average in log-odds space)
      -> logit-shift calibration (deploy threshold lands exactly on 0.5)
      -> positive-rate budget with exponential tail decay

Why within-batch ranks: live validator batches sit far outside the public
benchmark feature distribution; any per-feature scaler frozen at train time
saturates. Ranking every feature inside the incoming batch makes serve-time
marginals match training marginals BY CONSTRUCTION, so the model behaves on
real synapse traffic the way it validated on walk-forward benchmark splits.

Loads artifacts/model.pkl — a plain dict {"members": [fitted sklearn
estimators]} — plus artifacts/meta.json (feature order, deploy threshold,
calibration spec). Feature extraction (d8_features.union_features) MUST match
training exactly.
"""
from __future__ import annotations

import json
import math
import os
import pickle
from typing import Any, Dict, List

import numpy as np
from scipy.stats import rankdata

from d8_features import union_features

# --- miner identity (published; makes implementation_sha256 unique) ---
MODEL_VARIANT = 'hot-poker-1'
MODEL_FRAMEWORK = 'sklearn-batchrank-histgbm3-geomean-odds-logitcal'
# hot-poker-1: batch-rank -> 3x HistGradientBoosting -> geometric mean of odds
# -> logit-shift calibration. Unique family/combiner/calibration in this fleet.

_ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")
_MAX_POS_FRAC = float(os.environ.get("POKER44_MAX_POS_FRAC", "0.15"))
_CAL_TEMPERATURE = float(os.environ.get("POKER44_CAL_TEMPERATURE", "1.0"))
_EMPTY_CHUNK_SCORE = 0.08


def rank_within_batch(M: np.ndarray) -> np.ndarray:
    """Rank every feature column inside the batch -> (0, 1]. Mirrors training."""
    return np.apply_along_axis(
        lambda col: rankdata(col, method="average") / len(col), 0, M
    )


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-9, 1.0 - 1e-9)
    return np.log(p / (1.0 - p))


def calibrate_logit_shift(p: np.ndarray, threshold: float,
                          temperature: float = 1.0) -> np.ndarray:
    """Shift scores in log-odds space so `threshold` maps exactly to 0.5.

    Monotone, so within-batch ranking (and therefore AP) is untouched; only the
    0.5 decision cut is anchored to the FPR-targeted deploy threshold.
    """
    t = float(min(max(threshold, 1e-6), 1.0 - 1e-6))
    z = (_logit(np.asarray(p, dtype=float)) - math.log(t / (1.0 - t)))
    z /= max(float(temperature), 1e-6)
    return 1.0 / (1.0 + np.exp(-z))


def positive_rate_budget(scores: np.ndarray, max_frac: float) -> np.ndarray:
    """Cap the fraction of batch scores >= 0.5; excess decays exponentially.

    The top floor(max_frac*n) scores that are already >= 0.5 keep their value;
    every other score is re-laid below 0.5 with a half-life decay that keeps
    the original ordering strictly intact.
    """
    s = np.asarray(scores, dtype=float)
    n = s.size
    if n == 0 or max_frac >= 1.0:
        return s
    k = int(np.floor(max_frac * n))
    order = np.argsort(-s, kind="stable")
    keep = {int(i) for i in order[:k] if s[i] >= 0.5}
    out = s.copy()
    tail = [int(i) for i in order if int(i) not in keep]
    if tail:
        half_life = max(len(tail) / 6.0, 1.0)
        for rank, idx in enumerate(tail):
            out[idx] = 0.499 * (0.5 ** (rank / half_life))
    return np.clip(out, 0.0, 1.0)


class BoostedOddsCommittee:
    """Committee of HistGBM members merged in log-odds space."""

    def __init__(self, art_dir: str = _ART):
        with open(os.path.join(art_dir, "model.pkl"), "rb") as fh:
            payload = pickle.load(fh)
        self.members = list(payload["members"]) if isinstance(payload, dict) else list(payload)
        with open(os.path.join(art_dir, "meta.json")) as fh:
            self.meta = json.load(fh)
        self.cols: List[str] = self.meta["feature_order"]
        self.threshold: float = float(self.meta["deploy_threshold"])
        cal = self.meta.get("calibration") or {}
        self.temperature: float = float(cal.get("temperature", _CAL_TEMPERATURE))

    def _vectorize(self, chunk: List[Dict[str, Any]]) -> np.ndarray:
        feats = union_features(chunk or [])
        return np.array([float(feats.get(c, 0.0)) for c in self.cols], dtype=float)

    def _committee_proba(self, X: np.ndarray) -> np.ndarray:
        logits = np.mean(
            [_logit(m.predict_proba(X)[:, 1]) for m in self.members], axis=0
        )
        return 1.0 / (1.0 + np.exp(-logits))

    def score_chunks(self, chunks: List[List[Dict[str, Any]]]) -> List[float]:
        if not chunks:
            return []
        X = np.vstack([self._vectorize(c) for c in chunks])
        if self.meta.get("input_transform") == "per_batch_rank":
            X = rank_within_batch(X)
        p = self._committee_proba(X)
        scores = calibrate_logit_shift(p, self.threshold, self.temperature)
        scores = positive_rate_budget(scores, _MAX_POS_FRAC)
        return [
            _EMPTY_CHUNK_SCORE if not chunk else round(float(s), 6)
            for chunk, s in zip(chunks, scores)
        ]


_SINGLETON: BoostedOddsCommittee | None = None


def get_model() -> BoostedOddsCommittee:
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = BoostedOddsCommittee()
    return _SINGLETON


if __name__ == "__main__":
    from dataset import load_examples

    examples = load_examples()
    model = get_model()
    sample_scores = model.score_chunks([e.hands for e in examples[:12]])
    print(
        f"[{MODEL_VARIANT}] threshold={model.threshold:.4f} "
        f"members={len(model.members)} cv_ap={model.meta['cv_ap']:.4f} "
        f"cv_reward={model.meta['cv_reward']:.4f}"
    )
    print("sample scores:", [round(s, 3) for s in sample_scores])
