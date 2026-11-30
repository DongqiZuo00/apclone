"""Statistics for the pre-registered analysis plan (numpy + stdlib only).

Units of analysis: snapshot (Study 1), initial seed (Study 2), start pose
(Study 3). Probe-level outcomes inside one branch are NOT independent
samples; tests here always run on unit-level summaries. Confidence intervals
use the cluster bootstrap (cluster = training seed); p-values use sign-flip
or label permutation tests (exact when the unit count is small).
"""

from __future__ import annotations

import itertools
import math
from statistics import NormalDist

import numpy as np

_N = NormalDist()


def n_per_type(sigma: float, delta: float, alpha: float = 0.05, power: float = 0.80) -> int:
    """Units per failure type for the two-group interaction contrast."""
    z = _N.inv_cdf(1 - alpha / 2) + _N.inv_cdf(power)
    return int(math.ceil(2 * z * z * sigma * sigma / (delta * delta)))


def _as_clusters(values, clusters):
    values = np.asarray(values, dtype=float)
    clusters = np.arange(len(values)) if clusters is None else np.asarray(clusters)
    keys = list(dict.fromkeys(clusters.tolist()))
    return [values[clusters == k] for k in keys]


def bootstrap_mean_ci(values, clusters=None, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    groups = _as_clusters(values, clusters)
    if sum(len(g) for g in groups) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(groups), size=len(groups))
        stats[b] = np.concatenate([groups[i] for i in pick]).mean()
    return (float(np.percentile(stats, 100 * alpha / 2)), float(np.percentile(stats, 100 * (1 - alpha / 2))))


def bootstrap_diff_ci(x, cx, y, cy, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    """CI for mean(x) - mean(y), resampling clusters within each group."""
    gx, gy = _as_clusters(x, cx), _as_clusters(y, cy)
    if not gx or not gy:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        sx = np.concatenate([gx[i] for i in rng.integers(0, len(gx), size=len(gx))])
        sy = np.concatenate([gy[i] for i in rng.integers(0, len(gy), size=len(gy))])
        stats[b] = sx.mean() - sy.mean()
    return (float(np.percentile(stats, 100 * alpha / 2)), float(np.percentile(stats, 100 * (1 - alpha / 2))))


_T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
         2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]
_T950 = [6.314, 2.920, 2.353, 2.132, 2.015, 1.943, 1.895, 1.860, 1.833, 1.812, 1.796, 1.782, 1.771, 1.761, 1.753,
         1.746, 1.740, 1.734, 1.729, 1.725, 1.721, 1.717, 1.714, 1.711, 1.708, 1.706, 1.703, 1.701, 1.699, 1.697]


def t_quantile(df: int, alpha: float) -> float:
    """Two-sided Student t critical value for alpha in {0.05, 0.10}; normal beyond df 30."""
    if alpha not in (0.05, 0.10):
        raise ValueError("t_quantile supports alpha 0.05 and 0.10")
    if df < 1:
        return float("nan")
    if df > 30:
        return _N.inv_cdf(1 - alpha / 2)
    return (_T975 if alpha == 0.05 else _T950)[df - 1]


MIN_CLUSTERS_BOOTSTRAP = 10


def _cluster_means(values, clusters) -> np.ndarray:
    return np.array([g.mean() for g in _as_clusters(values, clusters) if len(g)])


def mean_ci(values, clusters=None, alpha: float = 0.05, n_boot: int = 2000, seed: int = 0):
    """CI for the mean. Cluster bootstrap with >= 10 clusters; otherwise a t
    interval on cluster means (df = clusters - 1), which stays honest when
    there are only a few training seeds."""
    cm = _cluster_means(values, clusters)
    if len(cm) >= MIN_CLUSTERS_BOOTSTRAP:
        return bootstrap_mean_ci(values, clusters, n_boot=n_boot, alpha=alpha, seed=seed)
    if len(cm) < 2:
        return (float("nan"), float("nan"))
    se = cm.std(ddof=1) / math.sqrt(len(cm))
    t = t_quantile(len(cm) - 1, alpha)
    return (float(cm.mean() - t * se), float(cm.mean() + t * se))


def diff_ci(x, cx, y, cy, alpha: float = 0.05, n_boot: int = 2000, seed: int = 0):
    """CI for mean(x) - mean(y) (independent groups). Bootstrap with enough
    clusters, else Welch-style t on cluster means with df = min(Gx, Gy) - 1."""
    mx, my = _cluster_means(x, cx), _cluster_means(y, cy)
    if min(len(mx), len(my)) >= MIN_CLUSTERS_BOOTSTRAP:
        return bootstrap_diff_ci(x, cx, y, cy, n_boot=n_boot, alpha=alpha, seed=seed)
    if min(len(mx), len(my)) < 2:
        return (float("nan"), float("nan"))
    se = math.sqrt(mx.var(ddof=1) / len(mx) + my.var(ddof=1) / len(my))
    t = t_quantile(min(len(mx), len(my)) - 1, alpha)
    d = float(np.mean(x) - np.mean(y))
    return (d - t * se, d + t * se)


def signflip_pvalue(d, alternative: str = "two-sided", n_perm: int = 10000, seed: int = 0) -> float:
    """Sign-flip test of mean(d) = 0. Exact enumeration when len(d) <= 14."""
    d = np.asarray(d, dtype=float)
    n = len(d)
    if n == 0:
        return float("nan")
    obs = d.mean()
    if n <= 14:
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=n)))
    else:
        signs = np.random.default_rng(seed).choice((-1.0, 1.0), size=(n_perm, n))
    perm = (signs * d).mean(axis=1)
    eps = 1e-12
    if alternative == "greater":
        hits = (perm >= obs - eps).sum()
    elif alternative == "less":
        hits = (perm <= obs + eps).sum()
    else:
        hits = (np.abs(perm) >= abs(obs) - eps).sum()
    if n <= 14:
        return float(hits / len(perm))
    return float((hits + 1) / (n_perm + 1))


def permutation_diff_pvalue(x, y, alternative: str = "two-sided", n_perm: int = 10000, seed: int = 0) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) == 0 or len(y) == 0:
        return float("nan")
    pooled = np.concatenate([x, y])
    obs = x.mean() - y.mean()
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        s = pooled[: len(x)].mean() - pooled[len(x):].mean()
        if alternative == "greater":
            hits += s >= obs - 1e-12
        elif alternative == "less":
            hits += s <= obs + 1e-12
        else:
            hits += abs(s) >= abs(obs) - 1e-12
    return float((hits + 1) / (n_perm + 1))


def holm(pvalues: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (NaN treated as 1)."""
    p = np.array([1.0 if (v is None or not np.isfinite(v)) else v for v in pvalues], dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def cohen_kappa(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) == 0:
        return float("nan")
    po = float((a == b).mean())
    pa, pb = a.mean(), b.mean()
    pe = float(pa * pb + (1 - pa) * (1 - pb))
    return 1.0 if pe >= 1.0 else (po - pe) / (1 - pe)


def tost_equivalent(ci90_low: float, ci90_high: float, margin: float) -> bool:
    """Two one-sided tests via the 90% CI: equivalent iff it lies inside (-margin, margin)."""
    return bool(np.isfinite(ci90_low) and ci90_low > -margin and ci90_high < margin)


def total_variation(p: dict, q: dict) -> float:
    keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys)
