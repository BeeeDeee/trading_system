"""H-0225: auction dealer overload spills into credit.

Short (long) IG credit ETFs vs Treasury ETFs for hold_days sessions after a high (low)
standardized primary-dealer takedown at 5y/7y/10y/30y coupon auctions.
"""
import numpy as np

PARAMS = {"hold_days": 5, "k": 0.5}

DATASET = "treasury_auction_results_1d"
TENORS = ("y05", "y07", "y10", "y30")
CREDIT = ("LQD", "VCIT")
TREASURY = ("IEF", "IEI", "TLH")
LOOKBACK = 12  # previous auctions of the same tenor (card: fixed 12)


def tenor_z(share, lookback=LOOKBACK):
    """z of each auction value against the previous `lookback` auctions of the same tenor.

    share: (T,) float, NaN on sessions without an auction. Returns (T,) z, NaN where the tenor
    gives no value (no auction, fewer than `lookback` previous auctions, or zero std).
    Uses only auctions strictly before d. Std is the sample std (ddof=1) of the 12 values.
    """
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


def auction_score(z_list):
    """S(d) = mean of the valid tenor z values on d; NaN where none is valid."""
    Z = np.vstack([np.asarray(z, dtype=float) for z in z_list])
    valid = np.isfinite(Z)
    n = valid.sum(axis=0)
    tot = np.where(valid, Z, 0.0).sum(axis=0)
    S = np.full(Z.shape[1], np.nan)
    ok = n > 0
    S[ok] = tot[ok] / n[ok]
    return S


def book_side(S, k, hold_days):
    """Side of the book decided after the close of each row: -1 (short credit) after a HIGH
    event, +1 (long credit) after a LOW event, held on decision rows d..d+hold_days-1 (i.e. from
    the open of d+1 to the open of d+1+hold_days); a new event replaces side and restarts the
    hold; |S| < k changes nothing; otherwise 0 (flat)."""
    S = np.asarray(S, dtype=float)
    T = S.shape[0]
    with np.errstate(invalid="ignore"):
        high = np.isfinite(S) & (S >= k)
        low = np.isfinite(S) & (S <= -k)
    ev = high | low
    ev_side = np.where(high, -1.0, np.where(low, 1.0, 0.0))
    rows = np.arange(T)
    last = np.maximum.accumulate(np.where(ev, rows, -1)) if T else np.zeros(0, dtype=int)
    active = (last >= 0) & (rows - last < int(hold_days))
    side = np.zeros(T)
    side[active] = ev_side[last[active]]
    return side


def signal_score(data):
    z_list = [tenor_z(data.series[DATASET + "." + t + ".dealer_share"]) for t in TENORS]
    return auction_score(z_list)


def target_weights(data, params):
    k = float(params["k"])
    hold_days = int(params["hold_days"])
    T = len(data.dates)
    N = len(data.instruments)

    S = signal_score(data)
    side = book_side(S, k, hold_days)

    credit_cols = [data.col(n) for n in CREDIT]
    tsy_cols = [data.col(n) for n in TREASURY]
    priced = np.isfinite(np.asarray(data.close, dtype=float)) & np.asarray(data.listed, dtype=bool)

    w = np.zeros((T, N))
    for cols, sign in ((credit_cols, 1.0), (tsy_cols, -1.0)):
        p = priced[:, cols]
        n = p.sum(axis=1)
        per = np.where(n > 0, 0.5 / np.maximum(n, 1), 0.0)
        w[:, cols] = sign * side[:, None] * per[:, None] * p
    return w
