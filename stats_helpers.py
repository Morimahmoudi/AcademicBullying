"""Estimation helpers: Wilson intervals, conditional proportions, bootstrap."""
import numpy as np
import pandas as pd
from scipy import stats


def wilson(k, n, alpha=0.05):
    """Wilson score interval for a binomial proportion."""
    k = np.asarray(k, float)
    n = np.asarray(n, float)
    z = stats.norm.ppf(1 - alpha / 2)
    with np.errstate(invalid='ignore', divide='ignore'):
        p = k / n
        denom = 1 + z ** 2 / n
        centre = (p + z ** 2 / (2 * n)) / denom
        half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return p, centre - half, centre + half


def prop_row(mask, y):
    """Endorsement proportion of y (0/1, NaN allowed) within boolean mask."""
    s = y[mask]
    s = s[s.notna()]
    n = len(s)
    k = int(s.sum())
    if n == 0:
        return dict(n=0, k=0, p=np.nan, lo=np.nan, hi=np.nan)
    p, lo, hi = wilson(k, n)
    return dict(n=n, k=k, p=float(p), lo=float(lo), hi=float(hi))


def fisher_vs_complement(mask, y):
    """Two-sided Fisher exact test: subgroup vs the rest of the analytic set."""
    s = y[y.notna()]
    m = mask.reindex(s.index).fillna(False).astype(bool)
    a = int(s[m].sum()); b = int((1 - s[m]).sum())
    c = int(s[~m].sum()); d = int((1 - s[~m]).sum())
    if min(a + b, c + d) == 0:
        return np.nan, np.nan
    orr, p = stats.fisher_exact([[a, b], [c, d]])
    return float(orr), float(p)


def bh_fdr(pvals):
    """Benjamini-Hochberg adjusted p-values (NaN-safe)."""
    p = np.asarray(pvals, float)
    ok = ~np.isnan(p)
    out = np.full_like(p, np.nan)
    pv = p[ok]
    m = pv.size
    if m == 0:
        return out
    order = np.argsort(pv)
    ranked = pv[order] * m / (np.arange(m) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(m)
    adj[order] = np.clip(ranked, 0, 1)
    out[ok] = adj
    return out
