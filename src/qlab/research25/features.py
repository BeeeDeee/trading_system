"""Regimes, counter-moves, triggers and stops of research 25 (prereg §5).

Point-in-time contract: every array returned here has row t computed from bars 0..t only (closes up to the
end of bar t). Higher-timeframe values at bar t come from the last M/H group that is complete at the end of
t; the group in progress is never used.
"""

from dataclasses import dataclass

import numpy as np
from numba import njit

H_KINDS_V1 = ("H1", "H2", "H3")       # SMA, EMA, MOM on both M and H (prereg v1.0 grid)
C_KINDS_V1 = ("C1", "C2", "C3")       # 1h EMA trend down, 6h shock, RSI(14) < 30
S_KINDS_V1 = ("S1", "S2", "S3", "S4") # NOW, PIVOT, PDL, REV
# grid extension X (prereg §14, 2026-12-24): H4 STRICT (H1 & H2 & H3), H5 HONLY (H1 on the H timeframe only);
# C4 RSI(2) < 10, C5 drawdown 3 ATR from the 24-bar max close, C6 three lower closes; S5 HAMMER, S6 RECLAIM
H_KINDS = H_KINDS_V1 + ("H4", "H5")
C_KINDS = C_KINDS_V1 + ("C4", "C5", "C6")
S_KINDS = S_KINDS_V1 + ("S5", "S6")
HAMMER = 0.6
DD_ATR = 3.0
DD_WINDOW = 24
ARM_WINDOW = 6
ATR_N = 14
BUF = 0.25
TOUCH = 0.1
S1_STOP_ATR = 2.0
PIVOT_K = 3


# ---------------------------------------------------------------------------------------------- indicators

def sma(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        cs = np.concatenate([[0.0], np.cumsum(x)])
        out[n - 1:] = (cs[n:] - cs[:-n]) / n
    return out


@njit(cache=True)
def ema(x: np.ndarray, n: int) -> np.ndarray:
    """EMA seeded with x[0]; the first n-1 values are NaN (warm-up)."""
    out = np.full(len(x), np.nan)
    a = 2.0 / (n + 1.0)
    e = 0.0
    for i in range(len(x)):
        e = x[i] if i == 0 else a * x[i] + (1 - a) * e
        if i >= n - 1:
            out[i] = e
    return out


@njit(cache=True)
def rsi_wilder(c: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(c), np.nan)
    if len(c) <= n:
        return out
    g = 0.0
    lo = 0.0
    for i in range(1, n + 1):
        d = c[i] - c[i - 1]
        g += max(d, 0.0)
        lo += max(-d, 0.0)
    g /= n
    lo /= n
    for i in range(n, len(c)):
        if i > n:
            d = c[i] - c[i - 1]
            g = (g * (n - 1) + max(d, 0.0)) / n
            lo = (lo * (n - 1) + max(-d, 0.0)) / n
        out[i] = 100.0 if lo == 0 else 100.0 - 100.0 / (1.0 + g / lo)
    return out


def atr(h: np.ndarray, l: np.ndarray, c: np.ndarray, n: int = ATR_N) -> np.ndarray:
    pc = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    tr[0] = h[0] - l[0]
    return sma(tr, n)


def rolling_std(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        cs = np.concatenate([[0.0], np.cumsum(x)])
        cs2 = np.concatenate([[0.0], np.cumsum(x * x)])
        s, s2 = cs[n:] - cs[:-n], cs2[n:] - cs2[:-n]
        out[n - 1:] = np.sqrt(np.maximum(s2 - s * s / n, 0.0) / (n - 1))
    return out


@njit(cache=True)
def pivot_support(l: np.ndarray, c: np.ndarray, k: int) -> np.ndarray:
    """Latest confirmed swing low (lower than the k bars before it, not undercut by the k bars after it)
    whose level is below close t. A pivot at bar j is confirmed at bar j + k."""
    n = len(l)
    out = np.full(n, np.nan)
    piv = np.empty(n)
    m = 0
    for t in range(n):
        j = t - k
        if j >= k:
            ok = True
            for i in range(j - k, j):
                if l[i] <= l[j]:
                    ok = False
            for i in range(j + 1, j + k + 1):
                if l[i] < l[j]:
                    ok = False
            if ok:
                piv[m] = l[j]
                m += 1
        for q in range(m - 1, max(-1, m - 51), -1):
            if piv[q] < c[t]:
                out[t] = piv[q]
                break
    return out


# ---------------------------------------------------------------------------------------------- groups

def groups(gid: np.ndarray, last: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray):
    """Group bars by id -> (group h, l, c, index of each bar's group, index of the last complete group)."""
    start = np.r_[True, gid[1:] != gid[:-1]]
    gi = np.cumsum(start) - 1
    starts = np.flatnonzero(start)
    ends = np.r_[starts[1:], len(gid)] - 1
    gh, gl, gc = np.maximum.reduceat(h, starts), np.minimum.reduceat(l, starts), c[ends]
    comp = np.where(last, gi, gi - 1)
    return gh, gl, gc, gi, comp


def regime_groups(kind: str, gc: np.ndarray) -> np.ndarray:
    """Regime per group close: True/False, NaN while the indicator is not defined (as float)."""
    with np.errstate(invalid="ignore"):
        if kind == "H1":
            s = sma(gc, 50)
            r = gc > s
            ok = np.isfinite(s)
        elif kind == "H2":
            e20, e50 = ema(gc, 20), ema(gc, 50)
            r = e20 > e50
            ok = np.isfinite(e50)
        elif kind == "H3":
            r = np.full(len(gc), False)
            r[20:] = gc[20:] / gc[:-20] - 1 > 0
            ok = np.arange(len(gc)) >= 49                   # same warm-up as the 50-period kinds
        else:
            raise ValueError(kind)
    return np.where(ok, r.astype(float), np.nan)


def _at(groupvals: np.ndarray, comp: np.ndarray) -> np.ndarray:
    v = np.full(len(comp), np.nan)
    ok = comp >= 0
    v[ok] = groupvals[comp[ok]]
    return v


# ---------------------------------------------------------------------------------------------- features

@dataclass
class Features:
    n: int
    atr: np.ndarray
    regime: dict[str, np.ndarray]     # H kind -> bool per bar
    avail: np.ndarray                 # all HTF indicators defined
    counter: dict[str, np.ndarray]    # C kind -> bool per bar
    support_pivot: np.ndarray
    support_pdl: np.ndarray
    low6: np.ndarray                  # min low of bars t-5..t
    prev_high: np.ndarray
    ema20: np.ndarray                 # 1h EMA(20) (S6)


def compute(bars: dict[str, np.ndarray], sigma_window: int) -> Features:
    o, h, l, c = bars["o"], bars["h"], bars["l"], bars["c"]
    n = len(c)
    if not np.isfinite(c).all():
        raise ValueError("non-finite closes: EMA/RSI would be NaN for the whole series")
    _, _, gcm, _, compm = groups(bars["m_id"], bars["m_last"], h, l, c)
    _, _, gch, _, comph = groups(bars["h_id"], bars["h_last"], h, l, c)
    _, gld, _, gid_d, _ = groups(bars["day_id"], np.zeros(n, bool), h, l, c)
    regime, avail = {}, np.ones(n, bool)
    for k in H_KINDS_V1:
        rm, rh = _at(regime_groups(k, gcm), compm), _at(regime_groups(k, gch), comph)
        avail &= np.isfinite(rm) & np.isfinite(rh)
        regime[k] = (np.nan_to_num(rm) > 0) & (np.nan_to_num(rh) > 0)
        if k == "H1":
            regime["H5"] = np.nan_to_num(rh) > 0                # H timeframe only; same `avail` as the others
    regime["H4"] = regime["H1"] & regime["H2"] & regime["H3"]
    with np.errstate(invalid="ignore", divide="ignore"):
        e20, e50 = ema(c, 20), ema(c, 50)
        lr = np.r_[0.0, np.log(c[1:] / c[:-1])]
        sd = rolling_std(lr, sigma_window)
        r6 = np.full(n, np.nan)
        r6[6:] = np.log(c[6:] / c[:-6])
        z = r6 / (sd * np.sqrt(6))                    # sigma of the last `sigma_window` 1h returns up to t
        real = bars["real"]
        real6 = np.zeros(n, bool)
        real6[6:] = real[6:] & real[:-6]
        rsi = rsi_wilder(c, 14)
        a14 = atr(h, l, c)
        maxc = np.full(n, np.nan)
        if n >= DD_WINDOW:
            maxc[DD_WINDOW - 1:] = np.lib.stride_tricks.sliding_window_view(c, DD_WINDOW).max(1)
        down3 = np.zeros(n, bool)
        down3[3:] = (c[3:] < c[2:-1]) & (c[2:-1] < c[1:-2]) & (c[1:-2] < c[:-3])
        counter = {"C1": e20 < e50, "C2": real6 & (z <= -1.5), "C3": rsi < 30,
                   "C4": rsi_wilder(c, 2) < 10, "C5": c <= maxc - DD_ATR * a14, "C6": down3}
    pdl = np.full(n, np.nan)
    ok = gid_d >= 1
    pdl[ok] = gld[gid_d[ok] - 1]
    low6 = np.minimum.reduce([np.r_[np.full(i, np.inf), l[:n - i]] for i in range(6)])
    low6[:5] = np.nan
    return Features(n=n, atr=a14, regime=regime, avail=avail, counter=counter,
                    support_pivot=pivot_support(l, c, PIVOT_K), support_pdl=pdl, low6=low6,
                    prev_high=np.r_[np.nan, h[:-1]], ema20=e20)


def _rolling_any(x: np.ndarray, w: int) -> np.ndarray:
    cs = np.concatenate([[0], np.cumsum(x.astype(np.int64))])
    idx = np.arange(len(x))
    return (cs[idx + 1] - cs[np.maximum(idx + 1 - w, 0)]) > 0


def signals(f: Features, bars: dict[str, np.ndarray], h_kind: str | None, c_kind: str, s_kind: str,
            entry_ok: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Signal bars (decision after close t, fill at open t+1) and their stop prices.

    `h_kind=None` drops the HTF condition (B_NOHTF). `entry_ok` = stage window, real bars t and t+1, and book
    filters such as the earnings blackout.
    """
    c, l = bars["c"], bars["l"]
    a = f.atr
    C = f.counter[c_kind]
    H = f.regime[h_kind] if h_kind else np.ones(f.n, bool)
    armed = H & f.avail & _rolling_any(C, ARM_WINDOW)
    with np.errstate(invalid="ignore"):
        if s_kind == "S1":
            trig = C & ~np.r_[False, C[:-1]]
            stop = c - S1_STOP_ATR * a
        elif s_kind in ("S2", "S3"):
            sup = f.support_pivot if s_kind == "S2" else f.support_pdl
            trig = (l <= sup + TOUCH * a) & (c > sup)
            stop = np.minimum(l, sup) - BUF * a
        elif s_kind == "S4":
            trig = c > f.prev_high
            stop = f.low6 - BUF * a
        elif s_kind == "S5":
            h = bars["h"]
            rng = h - l
            trig = (rng > 0) & ((c - l) >= HAMMER * rng)
            stop = l - BUF * a
        elif s_kind == "S6":
            e = f.ema20
            trig = (c > e) & np.r_[False, c[:-1] <= e[:-1]]
            stop = f.low6 - BUF * a
        else:
            raise ValueError(s_kind)
    ok = armed & trig & entry_ok & np.isfinite(a) & np.isfinite(stop)
    t = np.flatnonzero(ok)
    return t, stop[t]


def entry_mask(bars: dict[str, np.ndarray], lo: np.datetime64, hi: np.datetime64,
               blackout: np.ndarray | None = None) -> np.ndarray:
    """Bars t at which a signal may be taken: date in [lo, hi], bars t and t+1 real."""
    real = bars["real"]
    ok = (bars["date"] >= lo) & (bars["date"] <= hi) & real & np.r_[real[1:], False]
    if blackout is not None:
        ok &= ~blackout
    return ok
