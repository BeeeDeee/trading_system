"""H-0225 mechanism_test events: credit ETFs marked after HIGH (-1) / LOW (+1) auction sessions.

Same S(d) pipeline as strategy.py (copied; this file is separate). Treasury ETFs are never marked.
"""
import numpy as np

DATASET = "treasury_auction_results_1d"
TENORS = ("y05", "y07", "y10", "y30")
CREDIT = ("LQD", "VCIT")
LOOKBACK = 12


def _tenor_z(share, lookback=LOOKBACK):
    share = np.asarray(share, dtype=float)
    z = np.full(share.shape[0], np.nan)
    idx = np.flatnonzero(np.isfinite(share))
    vals = share[idx]
    for j in range(lookback, idx.size):
        win = vals[j - lookback:j]
        if win.max() == win.min():   # zero std (exact test, avoids rounding residue)
            continue
        sd = win.std(ddof=1)
        if not np.isfinite(sd) or sd <= 0.0:
            continue
        z[idx[j]] = (vals[j] - win.mean()) / sd
    return z


def _auction_score(z_list):
    Z = np.vstack([np.asarray(z, dtype=float) for z in z_list])
    valid = np.isfinite(Z)
    n = valid.sum(axis=0)
    tot = np.where(valid, Z, 0.0).sum(axis=0)
    S = np.full(Z.shape[1], np.nan)
    ok = n > 0
    S[ok] = tot[ok] / n[ok]
    return S


def events(data, params):
    k = float(params["k"])
    T = len(data.dates)
    N = len(data.instruments)
    S = _auction_score([_tenor_z(data.series[DATASET + "." + t + ".dealer_share"]) for t in TENORS])
    with np.errstate(invalid="ignore"):
        high = np.isfinite(S) & (S >= k)
        low = np.isfinite(S) & (S <= -k)
    ev = high | low
    day_side = np.where(high, -1.0, np.where(low, 1.0, 0.0))

    priced = np.isfinite(np.asarray(data.close, dtype=float)) & np.asarray(data.listed, dtype=bool)
    ok = priced & np.asarray(data.tradable, dtype=bool)
    if data.universe is not None:
        ok = ok & np.asarray(data.universe, dtype=bool)

    mask = np.zeros((T, N), dtype=bool)
    side = np.zeros((T, N))
    for name in CREDIT:
        j = data.col(name)
        mask[:, j] = ev & ok[:, j]
        side[:, j] = day_side
    return mask, side
