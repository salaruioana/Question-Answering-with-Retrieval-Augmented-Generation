"""Hybrid retrieval: fuse a sparse (BM25) and a dense (DPR) run. (Stretch goal.)

Two standard fusion rules:
* RRF (reciprocal rank fusion): score = sum over runs of 1 / (c + rank). Uses ranks only, so it
  needs no score calibration. Robust default.
* linear: min-max normalise each run's scores per query, then alpha * dense + (1-alpha) * sparse.
  A passage missing from one run gets 0 from that run.
"""

from __future__ import annotations

from . import Hits


def _rrf(runs: list[list[dict]], c: int) -> dict[str, float]:
    scores: dict[str, float] = {}
    for hits in runs:
        for h in hits:
            scores[h["pid"]] = scores.get(h["pid"], 0.0) + 1.0 / (c + h["rank"])
    return scores


def _minmax(hits: list[dict]) -> dict[str, float]:
    if not hits:
        return {}
    vals = [h["score"] for h in hits]
    lo, hi = min(vals), max(vals)
    span = hi - lo
    return {h["pid"]: (h["score"] - lo) / span if span > 0 else 1.0 for h in hits}


def fuse(sparse: list[dict], dense: list[dict], method: str = "rrf", depth: int = 100,
         c: int = 60, alpha: float = 0.5) -> Hits:
    """Fuse the hit lists of ONE query. Returns ranked (pid, fused_score)."""
    if method == "rrf":
        scores = _rrf([sparse, dense], c)
    elif method == "linear":
        s, d = _minmax(sparse), _minmax(dense)
        scores = {pid: alpha * d.get(pid, 0.0) + (1 - alpha) * s.get(pid, 0.0)
                  for pid in set(s) | set(d)}
    else:
        raise ValueError(f"unknown fusion method {method!r}")
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return ranked[:depth]
