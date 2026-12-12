"""Rank-k identification from a query-by-gallery score matrix, with ties counted fairly.

Attribute scores tie often (many gallery faces share the same attributes), so the rank of the true match is
its *expected* rank under random tie-breaking: 1 + (#scores above it) + (#other scores equal to it) / 2.
Rank-k is then the probability that the true match is in the top k under random tie-breaking.
"""
from __future__ import annotations

import numpy as np


def true_ranks(scores: np.ndarray, true_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (above, ties): for each query, #gallery scores strictly above the true one, #other equal ones."""
    s = np.asarray(scores, dtype=np.float64)
    t = s[np.arange(len(s)), true_idx][:, None]
    above = (s > t).sum(1)
    ties = (s == t).sum(1) - 1
    return above, ties


def hit_prob(above: np.ndarray, ties: np.ndarray, k: int) -> np.ndarray:
    """P(true match within top k) per query under uniform random tie-breaking."""
    slots = np.clip(k - above, 0, None)               # places left in the top k once the higher ones are in
    return np.clip(slots / (ties + 1), 0, 1)


def summary(above, ties, ks=(1, 5, 10, 50, 100), n_boot: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n = len(above)
    exp_rank = 1 + above + ties / 2
    out = {"n_queries": int(n), "mean_rank": float(exp_rank.mean()), "median_rank": float(np.median(exp_rank))}
    idx = rng.integers(0, n, size=(n_boot, n))
    for k in ks:
        h = hit_prob(above, ties, k)
        boots = h[idx].mean(1)
        out[f"rank{k}"] = float(h.mean())
        out[f"rank{k}_ci"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    rr = 1 / exp_rank
    out["mrr"] = float(rr.mean())
    return out


def cmc(above, ties, max_k: int) -> list[float]:
    return [float(hit_prob(above, ties, k).mean()) for k in range(1, max_k + 1)]


def paired_test(a_above, a_ties, b_above, b_ties, k: int, n_boot: int = 5000, seed: int = 0) -> dict:
    """Method A minus method B on rank-k (paired bootstrap CI) and on expected rank (Wilcoxon signed-rank)."""
    from scipy.stats import wilcoxon

    rng = np.random.default_rng(seed)
    ha, hb = hit_prob(a_above, a_ties, k), hit_prob(b_above, b_ties, k)
    d = ha - hb
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(1)
    ra, rb = 1 + a_above + a_ties / 2, 1 + b_above + b_ties / 2
    try:
        p = float(wilcoxon(ra, rb).pvalue)
    except ValueError:          # all differences zero
        p = 1.0
    return {"k": k, "diff": float(d.mean()), "diff_ci": [float(np.percentile(boots, 2.5)),
                                                          float(np.percentile(boots, 97.5))],
            "wilcoxon_rank_p": p}


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[name] = running
    return out
