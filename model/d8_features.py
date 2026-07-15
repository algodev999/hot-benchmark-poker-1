"""Union feature extractor for hot-poker-1 — reconstructs train==serve.

hot-poker-1 serves a boosted-tree committee on the UNION of phasberg (schema)
+ v2 features (543 dims).  ``union_features(chunk)`` reproduces EXACTLY the
``feature_order`` stored in ``artifacts/meta.json``:

  * "ph_" + <chunk_features(chunk) key>       -> 293 phasberg-schema features
  * "v2_" + <extract_features_v2(chunk) key>   -> 250 v2 features

Verified against meta.json: 293 + 250 = 543 columns, 0 missing.  This module
is part of the published serving surface (hashed into the manifest's
implementation_sha256): extraction here must match the training-side
extraction bit-for-bit, or the published hash would attest to code that
cannot reproduce the served scores.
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
