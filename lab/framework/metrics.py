"""Metrics used by the gates. Sharpe ratios are annualized with the calendar's own periods per year."""

import numpy as np

from math import sqrt
from statistics import NormalDist

from qlab.validation.metrics import max_drawdown
from qlab.validation.stats import expected_max_sharpe, probabilistic_sharpe

_N = NormalDist()


def periods_per_year(dates: np.ndarray) -> float:
    d = np.asarray(dates, dtype="datetime64[D]")
    years = (d[-1] - d[0]).astype(int) / 365.25
    return (len(d) - 1) / years if years > 0 else 252.0


def recency_weights(times: np.ndarray, half_life_years: float | None) -> np.ndarray | None:
    """Exponential recency weights of the rows of a window, mean 1: the last row weighs most and a row one
    half-life older weighs half. None (= every row equal) when no half-life is configured. The weights are
    anchored at the window's own last row, so a dev window is weighted from the end of dev."""
    if not half_life_years:
        return None
    t = np.asarray(times).astype("datetime64[m]")
    age_years = (t[-1] - t).astype(np.int64) / (60.0 * 24.0 * 365.25)
    w = 0.5 ** (age_years / half_life_years)
    return w / w.mean()


def effective_n(w: np.ndarray | None, n: int) -> float:
    """Kish effective sample size of the weights; n for equal weights."""
    if w is None:
        return float(n)
    return float(w.sum() ** 2 / (w * w).sum())


def _wmean_wstd(x: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted mean and standard deviation along axis 0 (reliability weights; equals ddof=1 for equal weights)."""
    v1, v2 = w.sum(), (w * w).sum()
    mu = (w[:, None] * x).sum(axis=0) / v1 if x.ndim == 2 else float((w * x).sum() / v1)
    dev = x - mu
    var = ((w[:, None] * dev * dev).sum(axis=0) if x.ndim == 2 else float((w * dev * dev).sum())) / (v1 - v2 / v1)
    return mu, np.sqrt(var)


def per_period_sharpe(r: np.ndarray, w: np.ndarray | None = None) -> float:
    """Sharpe ratio per period (not annualized), recency-weighted when `w` is given."""
    r = np.asarray(r, dtype=float)
    if w is None:
        sd = r.std(ddof=1)
        return float(r.mean() / sd) if sd > 0 else 0.0
    mu, sd = _wmean_wstd(r, w)
    return float(mu / sd) if sd > 0 else 0.0


def sharpe(r: np.ndarray, ppy: float, w: np.ndarray | None = None) -> float:
    return per_period_sharpe(r, w) * float(np.sqrt(ppy))


def weighted_psr(r: np.ndarray, sr_benchmark: float, w: np.ndarray | None = None) -> float:
    """Probabilistic Sharpe ratio. With weights, the weighted Sharpe and moments are used and the sample length
    is the Kish effective size, so a recency-weighted test is not more confident than its information allows."""
    r = np.asarray(r, dtype=float)
    if w is None:
        return probabilistic_sharpe(r, sr_benchmark)
    n = effective_n(w, len(r))
    sr = per_period_sharpe(r, w)
    mu = float((w * r).sum() / w.sum())
    sd0 = sqrt(float((w * (r - mu) ** 2).sum() / w.sum()))
    z = (r - mu) / sd0
    skew, kurt = float((w * z ** 3).sum() / w.sum()), float((w * z ** 4).sum() / w.sum())
    denom = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr
    return _N.cdf((sr - sr_benchmark) * sqrt(max(n - 1.0, 0.0)) / sqrt(max(denom, 1e-12)))


def max_dd(r: np.ndarray) -> float:
    return max_drawdown(np.cumprod(1.0 + np.asarray(r, dtype=float)))[0]


def cagr(r: np.ndarray, ppy: float) -> float:
    years = len(r) / ppy
    return float(np.prod(1.0 + np.asarray(r)) ** (1 / years) - 1) if years > 0 else float("nan")


def bootstrap_mean_lower(x: np.ndarray, level: float, n_boot: int, mean_block: float, seed: int = 0) -> float:
    """One-sided lower bound of the mean at `level` under the stationary bootstrap (Politis-Romano).
    Vectorized version of qlab.validation.stats.stationary_bootstrap_indices (same distribution)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    offsets = np.arange(n)
    for b in range(n_boot):
        starts = rng.random(n) < 1.0 / mean_block
        starts[0] = True
        block = np.cumsum(starts) - 1
        first = np.flatnonzero(starts)
        pos = rng.integers(n, size=len(first))
        idx = (pos[block] + offsets - first[block]) % n
        means[b] = x[idx].mean()
    return float(np.quantile(means, 1.0 - level))


def bootstrap_sharpe_diffs(r: np.ndarray, b: np.ndarray, n_boot: int, mean_block: float, seed: int = 0,
                           w: np.ndarray | None = None) -> np.ndarray:
    """Stationary-bootstrap draws of the per-period Sharpe(r) - Sharpe(b), paired rows resampled together.
    With recency weights `w` each resampled row carries its own weight (weighted Sharpe in every draw)."""
    x = np.column_stack([r, b]).astype(float)
    n = len(x)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    offsets = np.arange(n)
    for k in range(n_boot):
        starts = rng.random(n) < 1.0 / mean_block
        starts[0] = True
        block = np.cumsum(starts) - 1
        first = np.flatnonzero(starts)
        idx = (rng.integers(n, size=len(first))[block] + offsets - first[block]) % n
        s = x[idx]
        if w is None:
            mu, sd = s.mean(axis=0), s.std(axis=0, ddof=1)
        else:
            mu, sd = _wmean_wstd(s, w[idx])
        sr = np.where(sd > 0, mu / np.where(sd > 0, sd, 1), 0.0)
        diffs[k] = sr[0] - sr[1]
    return diffs


def bootstrap_sharpe_diff_lower(r: np.ndarray, b: np.ndarray, level: float, n_boot: int, mean_block: float,
                                seed: int = 0, ppy: float = 1.0, w: np.ndarray | None = None) -> float:
    """One-sided lower bound of Sharpe(r) - Sharpe(b), annualized with `ppy` periods per year (1 = per period).
    Only the sign is a gate; the unit matters for reading it."""
    return float(np.quantile(bootstrap_sharpe_diffs(r, b, n_boot, mean_block, seed, w), 1.0 - level) * np.sqrt(ppy))


def deflated_sharpe_diff(r: np.ndarray, b: np.ndarray, n_trials: int, trial_var: float, w: np.ndarray | None = None,
                         n_boot: int = 2000, mean_block: float = 20, seed: int = 0) -> dict:
    """Deflated test of a book against a risky benchmark: P(true Sharpe(r) - Sharpe(b) > the best difference expected
    from `n_trials` unskilled trials). A book that holds most of its benchmark shares its noise, so the difference
    is known far better than either Sharpe; `se` is its paired bootstrap standard error. `trial_var` is the variance
    of the trials' stand-alone per-period Sharpes (at least 1 / n_eff); it is carried over to differences in units
    of sampling error, i.e. times se^2 * n_eff."""
    diff = per_period_sharpe(r, w) - per_period_sharpe(b, w)
    se = float(bootstrap_sharpe_diffs(r, b, n_boot, mean_block, seed, w).std(ddof=1))
    if not se > 1e-9:                          # the book is its benchmark: nothing to test
        return {"sharpe_diff": diff, "se": se, "hurdle": 0.0, "dsr": 0.0}
    hurdle = expected_max_sharpe(n_trials, trial_var * se * se * effective_n(w, len(r)))
    return {"sharpe_diff": diff, "se": se, "hurdle": hurdle, "dsr": _N.cdf((diff - hurdle) / se)}


def block_log_return_share(r: np.ndarray, n_blocks: int) -> tuple[np.ndarray, float]:
    """Log return of each block and the largest block's share of the total (inf if the total is <= 0)."""
    blocks = np.array([np.log1p(np.asarray(b)).sum() for b in np.array_split(np.asarray(r, dtype=float), n_blocks)])
    total = float(blocks.sum())
    return blocks, float(blocks.max() / total) if total > 0 else float("inf")


def position_entries(held: np.ndarray, eps: float = 1e-6) -> int:
    """Number of times any instrument goes from flat to a position (long or short) at a close."""
    on = np.abs(held) > eps
    return int((on[1:] & ~on[:-1]).sum() + on[0].sum())

