"""H-0275 mechanism test: at each weekly rebalance (Friday row), mark underlyings selected into the long leg
(+1, top_k of E within their own-move half) or the short leg (-1, bottom top_k of E within the half).
Same pipeline as strategy.py (copied: diagnostic.py is a separate file). Twin funds are never marked."""
import math

import numpy as np
from lab.framework.api import total_return_index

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

Z_LOOKBACK = 252
Z_MIN_COUNT = 200
VOL_N = 63
MIN_ELIGIBLE = 12


def _pair_sums(dv_bull, dv_bear):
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


def _lean(bull, bear, act, L):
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


def _own_z(x, L):
    T = x.shape[0]
    W = Z_LOOKBACK - L + 1
    padded = np.concatenate([np.full(Z_LOOKBACK, np.nan), x])
    win = np.lib.stride_tricks.sliding_window_view(padded, W)[:T]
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


def _vol63(r, bar):
    T = r.shape[0]
    out = np.full(T, np.nan)
    idx = np.flatnonzero(bar)[1:]
    if idx.size >= VOL_N:
        w = np.lib.stride_tricks.sliding_window_view(r[idx], VOL_N)
        out[idx[VOL_N - 1:]] = w.std(axis=1, ddof=1)
    return out


def _week_last_rows(dates):
    days = np.asarray(dates).astype(np.int64)
    return (days + 3) % 7 == 4


def _select(Z, M, sig, price, k):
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


def events(data, params):
    L = int(params["lean_days"])
    k = int(params["top_k"])
    dv = np.asarray(data.dollar_volume, dtype=float)
    close = np.asarray(data.close, dtype=float)
    listed = np.asarray(data.listed, dtype=bool)
    tradable = np.asarray(data.tradable, dtype=bool)
    ret_co = np.asarray(data.ret_co, dtype=float)
    ret_oc = np.asarray(data.ret_oc, dtype=float)
    tri = np.asarray(total_return_index(data), dtype=float)
    T = dv.shape[0]
    N = len(data.instruments)
    U = len(PAIRS)
    cols = np.array([data.col(u) for u in UNDERLYINGS], dtype=int)
    Z = np.full((T, U), np.nan)
    M = np.full((T, U), np.nan)
    sig = np.full((T, U), np.nan)
    price = np.zeros((T, U), dtype=bool)
    for u, (name, pairs) in enumerate(PAIRS):
        bull, bear, act = _pair_sums([dv[:, data.col(b)] for b, _ in pairs],
                                     [dv[:, data.col(s)] for _, s in pairs])
        Z[:, u] = _own_z(_lean(bull, bear, act, L), L)
        j = cols[u]
        bar = np.isfinite(close[:, j]) & listed[:, j]
        price[:, u] = bar
        r = (1.0 + np.nan_to_num(ret_co[:, j])) * (1.0 + np.nan_to_num(ret_oc[:, j])) - 1.0
        sig[:, u] = _vol63(r, bar)
        if T > L:
            with np.errstate(divide="ignore", invalid="ignore"):
                mv = tri[L:, j] / tri[:-L, j] - 1.0
            M[L:, u] = mv / (sig[L:, u] * math.sqrt(L))

    mask = np.zeros((T, N), dtype=bool)
    side = np.zeros((T, N), dtype=float)
    for t in np.flatnonzero(_week_last_rows(data.dates)):
        sel = _select(Z[t], M[t], sig[t], price[t], k)
        if sel is None:
            continue
        lo, sh = sel
        mask[t, cols[lo]] = True
        side[t, cols[lo]] = 1.0
        mask[t, cols[sh]] = True
        side[t, cols[sh]] = -1.0
    if data.universe is not None:
        mask &= np.asarray(data.universe, dtype=bool)
    mask &= tradable
    side = np.where(mask, side, 0.0)
    return mask, side
