"""Evaluation metrics: Exact Match, token F1, Recall@k, bootstrap confidence intervals.

NQ-open has several acceptable gold answers per question; following standard practice we take
the maximum score over the gold answers.
"""

from __future__ import annotations

from collections import Counter
from typing import Sequence

import numpy as np

from .text import answer_tokens, normalize_answer


def exact_match_score(prediction: str, golds: Sequence[str]) -> float:
    """1.0 if the normalised prediction equals any normalised gold answer, else 0.0."""
    pred = normalize_answer(prediction)
    return float(any(pred == normalize_answer(g) for g in golds))


def _f1_single(prediction: str, gold: str) -> float:
    p, g = answer_tokens(prediction), answer_tokens(gold)
    if not p or not g:
        # Both empty -> perfect match; one empty -> no overlap.
        return float(p == g)
    common = Counter(p) & Counter(g)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(p), overlap / len(g)
    return 2 * precision * recall / (precision + recall)


def f1_score(prediction: str, golds: Sequence[str]) -> float:
    """Token-level F1 (SQuAD), max over gold answers."""
    return max((_f1_single(prediction, g) for g in golds), default=0.0)


def recall_at_k(flags_per_query: Sequence[Sequence[bool]], k: int) -> float:
    """Fraction of queries with at least one answer-containing passage in the top-k.

    ``flags_per_query[i][r]`` = does the passage at rank r (0-based) for query i contain an answer.
    """
    if not flags_per_query:
        return float("nan")
    return float(np.mean([any(flags[:k]) for flags in flags_per_query]))


def bootstrap_ci(values: Sequence[float], n_boot: int = 1000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean (e.g. of per-question EM)."""
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    means = v[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_pvalue(a: Sequence[float], b: Sequence[float], n_boot: int = 1000,
                            seed: int = 0) -> float:
    """One-sided paired bootstrap test of H0: mean(a) <= mean(b).

    ``a`` and ``b`` are per-question scores on the *same* questions, same order.
    A small value (e.g. < 0.05) is evidence that system A is genuinely better than B.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("paired bootstrap needs two equally long, non-empty score lists")
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
    return float(np.mean(diff[idx].mean(axis=1) <= 0))
