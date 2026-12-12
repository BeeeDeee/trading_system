"""H-0275 Leveraged-twin retail lean across asset classes.

Weekly, market-neutral: long the underlyings whose leveraged bear twins trade unusually much relative to
their bull twins (vs own history and vs the cross-section), short the mirror, legs formed within halves
of the own-move control M. Twin funds are signal only and always get weight 0.
"""
import math

import numpy as np
from lab.framework.api import total_return_index

PARAMS = {"lean_days": 5, "top_k": 2}

# underlying -> ((bull, bear), ...) as listed in the card
PAIRS = (
    ("SPY", (("SSO", "SDS"), ("UPRO", "SPXU"), ("SPXL", "SPXS"))),
    ("QQQ", (("QLD", "QID"), ("TQQQ", "SQQQ"))),
    ("IWM", (("UWM", "TWM"), ("TNA", "TZA"))),
    ("DIA", (("DDM", "DXD"), ("UDOW", "SDOW"))),
    ("XLF", (("UYG", "SKF"), ("FAS", "FAZ"))),
    ("XLE", (("DIG", "DUG"), ("ERX", "ERY"))),
    ("XLK", (("ROM", "REW"), ("TECL", "TECS"))),
    ("IYR", (("URE", "SRS"), ("DRN", "DRV"))),
    ("SMH", (("USD", "SSG"), ("SOXL", "SOXS"))),
    ("XLB", (("UYM", "SMN"),)),
    ("XLI", (("UXI", "SIJ"),)),
    ("XLV", (("RXL", "RXD"),)),
    ("XLU", (("UPW", "SDP"),)),
    ("XLY", (("UCC", "SCC"),)),
    ("XLP", (("UGE", "SZK"),)),
    ("IBB", (("BIB", "BIS"),)),
    ("GDX", (("NUGT", "DUST"),)),
    ("EEM", (("EET", "EEV"), ("EDC", "EDZ"))),
    ("EFA", (("EFO", "EFU"),)),
    ("FXI", (("XPP", "FXP"), ("YINN", "YANG"))),
    ("EWJ", (("EZJ", "EWV"),)),
    ("EWZ", (("UBR", "BZQ"),)),
    ("TLT", (("UBT", "TBT"), ("TMF", "TMV"))),
    ("IEF", (("UST", "PST"),)),
    ("GLD", (("UGL", "GLL"),)),
    ("SLV", (("AGQ", "ZSL"),)),
    ("USO", (("UCO", "SCO"),)),
    ("UNG", (("BOIL", "KOLD"),)),
    ("FXE", (("ULE", "EUO"),)),
    ("FXY", (("YCL", "YCS"),)),
)
UNDERLYINGS = tuple(p[0] for p in PAIRS)

Z_LOOKBACK = 252      # own-history window starts at t-252
Z_MIN_COUNT = 200     # defined LEAN values required in the own-history window
VOL_N = 63            # sessions of daily returns for the std
MIN_ELIGIBLE = 12     # fewer eligible underlyings -> hold nothing


def pair_sums(dv_bull, dv_bear):
    """dv_bull, dv_bear: lists of (T,) dollar-volume arrays of the pairs of one underlying.
    Returns per-day bull sum, bear sum over active pairs and whether any pair is active."""
    T = dv_bull[0].shape[0]
    bull = np.zeros(T)
    bear = np.zeros(T)
    act = np.zeros(T, dtype=bool)
    for b, s in zip(dv_bull, dv_bear):
        b = np.asarray(b, dtype=float)
        s = np.asarray(s, dtype=float)
        a = np.isfinite(b) & np.isfinite(s) & (b > 0) & (s > 0)
        bull += np.where(a, b, 0.0)
        bear += np.where(a, s, 0.0)
        act |= a
    return bull, bear, act


def lean(bull, bear, act, L):
    """LEAN(t) = log(sum_{t-L+1..t} bear / sum bull); NaN if any of the L days has no active pair."""
    T = bull.shape[0]
    out = np.full(T, np.nan)
    if T < L:
        return out
    sb = np.zeros(T - L + 1)
    ss = np.zeros(T - L + 1)
    ok = np.ones(T - L + 1, dtype=bool)
    for k in range(L):
        sl = slice(k, T - L + 1 + k)
        sb += bull[sl]
        ss += bear[sl]
        ok &= act[sl]
    with np.errstate(divide="ignore", invalid="ignore"):
        val = np.log(ss / sb)
    out[L - 1:] = np.where(ok, val, np.nan)
    return out


def own_z(x, L):
    """Z(t) = (x(t) - mean) / std, mean/std (ddof=1) of x over rows t-252..t-L (clipped at row 0),
    at least 200 defined values required."""
    T = x.shape[0]
    W = Z_LOOKBACK - L + 1
    padded = np.concatenate([np.full(Z_LOOKBACK, np.nan), x])
    win = np.lib.stride_tricks.sliding_window_view(padded, W)[:T]   # row t: x[t-252 .. t-L]
    fin = np.isfinite(win)
    cnt = fin.sum(axis=1)
    vals = np.where(fin, win, 0.0)
    mean = vals.sum(axis=1) / np.maximum(cnt, 1)
    dev = np.where(fin, win - mean[:, None], 0.0)
    var = (dev * dev).sum(axis=1) / np.maximum(cnt - 1, 1)
    sd = np.sqrt(var)
    ok = (cnt >= Z_MIN_COUNT) & (sd > 0) & np.isfinite(x)
    z = np.full(T, np.nan)
    z[ok] = (x[ok] - mean[ok]) / sd[ok]
    return z


def vol63(r, bar):
    """Std (ddof=1) of the last 63 daily returns of the instrument's own bars (the first bar has no
    return). Defined on bar rows only, once 63 returns exist."""
    T = r.shape[0]
    out = np.full(T, np.nan)
    idx = np.flatnonzero(bar)[1:]
    if idx.size >= VOL_N:
        w = np.lib.stride_tricks.sliding_window_view(r[idx], VOL_N)
        out[idx[VOL_N - 1:]] = w.std(axis=1, ddof=1)
    return out


def week_last_rows(dates):
    """Last XNYS session of the calendar week, approximated by weekday arithmetic: a Friday row.
    (Exchange holidays are unknown point-in-time; a week whose Friday is a holiday has no rebalance.)"""
    days = np.asarray(dates).astype(np.int64)      # datetime64[D] -> days since 1970-01-01
    weekday = (days + 3) % 7          # 0 = Monday (1970-01-01 was a Thursday)
    return weekday == 4


def select(Z, M, sig, price, k):
    """One decision row over the underlyings. Returns (long idx, short idx) or None if < 12 eligible."""
    elig = price & np.isfinite(Z) & np.isfinite(M) & np.isfinite(sig) & (sig > 0)
    ii = np.flatnonzero(elig)
    if ii.size < MIN_ELIGIBLE:
        return None
    E = Z[ii] - np.median(Z[ii])
    order = np.argsort(M[ii], kind="stable")
    h = ii.size // 2
    longs, shorts = [], []
    for half in (order[:h], order[h:]):
        e = E[half]
        top = half[np.argsort(-e, kind="stable")[:k]]
        bot = half[np.argsort(e, kind="stable")[:k]]
        longs.extend(ii[top].tolist())
        shorts.extend(ii[bot].tolist())
    return np.array(longs, dtype=int), np.array(shorts, dtype=int)


def signals(data, params):
    """Z, M, sigma63 and price over the 30 underlyings, (T, 30) each, plus their column indices."""
    L = int(params["lean_days"])
    dv = np.asarray(data.dollar_volume, dtype=float)
    close = np.asarray(data.close, dtype=float)
    listed = np.asarray(data.listed, dtype=bool)
    ret_co = np.asarray(data.ret_co, dtype=float)
    ret_oc = np.asarray(data.ret_oc, dtype=float)
    tri = np.asarray(total_return_index(data), dtype=float)
    T = dv.shape[0]
    U = len(PAIRS)
    cols = np.array([data.col(u) for u in UNDERLYINGS], dtype=int)
    Z = np.full((T, U), np.nan)
    M = np.full((T, U), np.nan)
    sig = np.full((T, U), np.nan)
    price = np.zeros((T, U), dtype=bool)
    for u, (name, pairs) in enumerate(PAIRS):
        bull, bear, act = pair_sums([dv[:, data.col(b)] for b, _ in pairs],
                                    [dv[:, data.col(s)] for _, s in pairs])
        Z[:, u] = own_z(lean(bull, bear, act, L), L)
        j = cols[u]
        bar = np.isfinite(close[:, j]) & listed[:, j]
        price[:, u] = bar
        r = (1.0 + np.nan_to_num(ret_co[:, j])) * (1.0 + np.nan_to_num(ret_oc[:, j])) - 1.0
        sig[:, u] = vol63(r, bar)
        if T > L:
            with np.errstate(divide="ignore", invalid="ignore"):
                mv = tri[L:, j] / tri[:-L, j] - 1.0
            M[L:, u] = mv / (sig[L:, u] * math.sqrt(L))
    return Z, M, sig, price, cols


def book(data, params):
    """(T, N) weights (NaN off rebalance rows) and (T, N) long / short selection masks."""
    k = int(params["top_k"])
    Z, M, sig, price, cols = signals(data, params)
    T = Z.shape[0]
    N = len(data.instruments)
    w = np.full((T, N), np.nan)
    long_m = np.zeros((T, N), dtype=bool)
    short_m = np.zeros((T, N), dtype=bool)
    for t in np.flatnonzero(week_last_rows(data.dates)):
        row = np.zeros(N)
        sel = select(Z[t], M[t], sig[t], price[t], k)
        if sel is not None:
            lo, sh = sel
            inv_l = 1.0 / sig[t, lo]
            inv_s = 1.0 / sig[t, sh]
            row[cols[lo]] = 0.5 * inv_l / inv_l.sum()
            row[cols[sh]] = -0.5 * inv_s / inv_s.sum()
            long_m[t, cols[lo]] = True
            short_m[t, cols[sh]] = True
        w[t] = row
    return w, long_m, short_m


def target_weights(data, params):
    w, _, _ = book(data, params)
    return w
