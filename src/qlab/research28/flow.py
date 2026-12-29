"""Features and signals of the event families (prereg §4-5). Row k uses rows <= k only; a signal at k fills at k+1.

`signals(d, v, twin, thr)` returns {"sig": int8, optional "stop", "xl", "xs"}. `twin=True` is the price twin B_PRICE;
`thr` overrides the threshold that the twin matches on (prereg §8).
"""

import numba as nb
import numpy as np

W30 = 30 * 288
MATCHED = ("FMOM", "ABS", "STACK", "SPOT", "FLOI", "OBI")       # families whose twin threshold is count-matched


def rsum(x: np.ndarray, n: int) -> np.ndarray:
    c = np.concatenate([[0.0], np.cumsum(x)])
    r = np.full(len(x), np.nan)
    if len(x) >= n:
        r[n - 1:] = c[n:] - c[:-n]
    return r


def lag(x: np.ndarray, n: int = 1) -> np.ndarray:
    r = np.full(len(x), np.nan)
    r[n:] = x[:-n]
    return r


def zscore(x: np.ndarray, n: int = W30, min_share: float = 0.75) -> np.ndarray:
    """(x - mean) / sd over the n rows before the current one; the first n rows use what exists (>= min_share·n)."""
    ok = np.isfinite(x)
    y = np.where(ok, x, 0.0)
    pad = np.zeros(n)
    k, s, q = (lag(rsum(np.concatenate([pad, a]), n)[n:]) for a in (ok.astype(float), y, y * y))
    with np.errstate(all="ignore"):
        mu = s / k
        sd = np.sqrt(np.maximum(q / k - mu * mu, 0.0))
        return np.where((k >= min_share * n) & (sd > 1e-12), (x - mu) / sd, np.nan)


@nb.njit(cache=True)
def extreme(c, n, mx):
    """Max (min) of the n values before each row; nan when any of them is missing."""
    out = np.full(len(c), np.nan)
    q = np.empty(len(c), np.int64)
    h = t = 0
    last_nan = -1
    for k in range(len(c)):
        while h < t and q[h] < k - n:
            h += 1
        if k >= n and last_nan < k - n and t > h:
            out[k] = c[q[h]]
        if np.isnan(c[k]):
            last_nan = k
            continue
        while t > h and ((c[q[t - 1]] <= c[k]) if mx else (c[q[t - 1]] >= c[k])):
            t -= 1
        q[t] = k
        t += 1
    return out


@nb.njit(cache=True)
def divergence(c, cvd, hour, N, gap):
    """-1: new N-row high of closes whose previous high is >= gap rows old and had a higher CVD; +1 mirrored."""
    out = np.zeros(len(c), np.int8)
    both = np.zeros(len(c), np.int8)               # the same extremes without the flow condition (price twin)
    for k in range(N, len(c)):
        if not hour[k] or np.isnan(c[k]) or np.isnan(c[k - N]) or np.isnan(cvd[k]):
            continue
        hi = lo = k - N
        for j in range(k - N, k - gap + 1):
            if c[j] > c[hi]:
                hi = j
            if c[j] < c[lo]:
                lo = j
        a, b = c[k] > c[hi], c[k] < c[lo]
        if not (a or b):
            continue
        for j in range(k - gap + 1, k):
            if c[j] >= c[k]:
                a = False
            if c[j] <= c[k]:
                b = False
        if a:
            both[k] = -1
            if cvd[k] < cvd[hi]:
                out[k] = -1
        elif b:
            both[k] = 1
            if cvd[k] > cvd[lo]:
                out[k] = 1
    return out, both


def hour_end(d: dict) -> np.ndarray:
    return (d["lo"] + np.arange(len(d["c"])) + 1) % 12 == 0


class Feat:
    """Lazy per-symbol features, cached as float32-safe float64 arrays."""

    def __init__(self, d: dict):
        self.d, self.m = d, {}
        self.hr = hour_end(d)
        self.lc = np.log(d["c"])

    def get(self, key, fn):
        if key not in self.m:
            self.m[key] = fn()
        return self.m[key]

    def imb(self, h: float, q="qv", b="tbq"):
        def f():
            n = int(h * 12)
            s = rsum(self.d[q], n)
            with np.errstate(all="ignore"):
                return np.where(s > 0, (2 * rsum(self.d[b], n) - s) / s, np.nan)
        return self.get(("imb", h, q), f)

    def zi(self, h):
        return self.get(("zi", h), lambda: zscore(self.imb(h)))

    def ret(self, h):
        return self.get(("r", h), lambda: self.lc - lag(self.lc, int(h * 12)))

    def zr(self, h):
        return self.get(("zr", h), lambda: zscore(self.ret(h)))

    def resid(self, h):
        """z of the 30-day no-constant regression residual of z(r_L) on z(I_L); beta from rows before k."""
        def f():
            x, y = self.zi(h), self.zr(h)
            g = np.isfinite(x) & np.isfinite(y)
            xx, yy = np.where(g, x, 0.0), np.where(g, y, 0.0)
            pad = np.zeros(W30)
            sxy, sxx, n = (lag(rsum(np.concatenate([pad, a]), W30)[W30:]) for a in (xx * yy, xx * xx, g.astype(float)))
            with np.errstate(all="ignore"):
                e = np.where((n >= 0.75 * W30) & (sxx > 0), y - sxy / sxx * x, np.nan)
            return zscore(e)
        return self.get(("e", h), f)

    def cvd(self):
        def f():
            q, dl = self.d["qv"], 2 * self.d["tbq"] - self.d["qv"]
            with np.errstate(all="ignore"):
                mu = lag(rsum(dl, W30) / rsum(q, W30))
            ok = np.isfinite(mu)
            return np.where(ok, np.cumsum(np.where(ok, dl - np.nan_to_num(mu) * q, 0.0)), np.nan)
        return self.get("cvd", f)

    def vol_ok(self):
        return self.get("vol", lambda: zscore(np.where(self.d["qv"] > 0, np.log1p(self.d["qv"]), np.nan), 288) > 0)

    def ext(self, n, mx):
        return self.get(("ext", n, mx), lambda: extreme(self.d["c"], n, mx))

    def atr(self):
        """Mean true range of the last 14 full UTC hours, defined at hour ends."""
        def f():
            d, off = self.d, (-self.d["lo"]) % 12
            n = (len(d["c"]) - off) // 12
            H, L, C = (d[k][off:off + n * 12].reshape(n, 12) for k in ("h", "l", "c"))
            hi, lo, cl = H.max(1), L.min(1), C[:, -1]
            pc = lag(cl)
            tr = np.fmax(hi - lo, np.fmax(np.abs(hi - pc), np.abs(lo - pc)))
            a = rsum(np.nan_to_num(tr), 14) / 14
            a[:14] = np.nan
            a[rsum(np.isnan(tr).astype(float), 14) > 0] = np.nan
            out = np.full(len(d["c"]), np.nan)
            out[off + 11:off + n * 12:12] = a
            return out
        return self.get("atr", f)


def vol_weight(d: dict) -> np.ndarray:
    """min(1, 40 % / annualised volatility of 1h log returns over the last 30 days) (prereg §6)."""
    lc = np.log(d["c"])
    r = lc - lag(lc, 12)
    ok = np.isfinite(r)
    pad = np.zeros(W30)
    s, n = (rsum(np.concatenate([pad, a]), W30)[W30:] for a in (np.where(ok, r * r, 0.0), ok.astype(float)))
    with np.errstate(all="ignore"):
        v = np.sqrt(s / n * 8760)
        return np.where((n >= 0.75 * W30) & (v > 0), np.minimum(1.0, 0.40 / v), np.nan)


def _th(x, t, on):
    with np.errstate(invalid="ignore"):
        return np.where(on & (x >= t), 1, np.where(on & (x <= -t), -1, 0))


def signals(F: Feat, v: dict, twin: bool = False, thr: float | None = None) -> dict:
    d, p, fam, hr = F.d, v["params"], v["family"], F.hr
    out = {}
    with np.errstate(invalid="ignore"):
        if fam == "FMOM":
            s = _th(F.zr(p["L_h"]) if twin else F.zi(p["L_h"]), p["z"] if thr is None else thr, hr)
        elif fam == "ABS":
            h, side = p["L_h"], 1 if v["direction"] == "passive" else -1
            if twin:
                s = side * _th(F.zr(h), p["resid_z"] if thr is None else thr, hr)
            else:
                x, e, t = F.zi(h), F.resid(h), p["resid_z"]
                s = side * np.where(hr & (x >= p["flow_z"]) & (e <= -t), -1, np.where(hr & (x <= -p["flow_z"]) & (e >= t), 1, 0))
        elif fam == "DIV":
            a, b = F.get(("div", p["N_h"]), lambda: divergence(d["c"], F.cvd(), hr, p["N_h"] * 12, p["gap_h"] * 12))
            s = b if twin else a
            if p["exit"] == "stop_target_2R":
                hh, ll = (np.fmax(extreme(d["h"], p["N_h"] * 12, True), d["h"]), np.fmin(extreme(d["l"], p["N_h"] * 12, False), d["l"]))
                out["stop"] = np.where(s < 0, hh + 0.5 * F.atr(), ll - 0.5 * F.atr())
        elif fam == "STACK":
            m, t = p["m"], p["z5"] if thr is None else thr
            x = F.zr(1 / 12) if twin else F.zi(1 / 12)
            up, dn = (rsum((g & F.vol_ok()).astype(float), m) == m for g in (x >= t, x <= -t))
            r = F.lc - lag(F.lc, m)
            s = np.where(up & (r > 0), 1, np.where(dn & (r < 0), -1, 0)) * (-1 if v["direction"] == "fade" else 1)
        elif fam == "BRK":
            n, x, t = p["N_h"] * 12, F.zi(4), p["flow_z"]
            up, dn = hr & (d["c"] > F.ext(n, True)), hr & (d["c"] < F.ext(n, False))
            if v["direction"] == "fade":
                s = np.where(up & (twin | (x <= -t)), -1, np.where(dn & (twin | (x >= t)), 1, 0))
            else:
                s = np.where(up & (twin | (x >= t)), 1, np.where(dn & (twin | (x <= -t)), -1, 0))
            if p["exit"] == "channel_10d":
                out["xl"], out["xs"] = hr & (d["c"] < F.ext(2880, False)), hr & (d["c"] > F.ext(2880, True))
        elif fam == "SPOT":
            h = p["L_h"]
            if twin:
                s = _th(F.zr(h), p.get("diff_z", 1.0) if thr is None else thr, hr) * (-1 if v["direction"] == "fade_perp" else 1)
            elif v["direction"] == "fade_perp":
                zs, zp = F.get(("zs", h), lambda: zscore(F.imb(h, "sqv", "stbq"))), F.zi(h)
                s = np.where(hr & (zp >= p["perp_z"]) & (zs <= p["spot_z"]), -1, np.where(hr & (zp <= -p["perp_z"]) & (zs >= p["spot_z"]), 1, 0))
            else:
                s = _th(F.get(("zd", h), lambda: zscore(F.imb(h, "sqv", "stbq") - F.imb(h))), p["diff_z"], hr)
        elif fam == "FLOI":
            h, n = p["L_h"], p["L_h"] * 12
            zo = F.get(("zo", h), lambda: zscore(d["oi"] / lag(d["oi"], n) - 1))
            oi_ok = zo >= p["doi_z"] if p["doi_z"] > 0 else zo <= p["doi_z"]
            x = _th(F.zr(h) if twin else F.zi(h), p["flow_z"] if thr is None else thr, hr & oi_ok)
            if p.get("price") == "not_with_flow":
                s = x if twin else -np.where(x * F.ret(h) <= 0, x, 0)
            else:
                s = x * (-1 if v["direction"] == "fade" else 1)
        elif fam == "OBI":
            h = p["L_h"]
            mean = lambda k: F.get((k, h), lambda: zscore(_avg(d[k], int(h * 12))))
            if v["direction"] == "follow_flow":
                t = p["flow_z"] if thr is None else thr
                s = _th(F.zr(h) if twin else F.zi(h), t, hr & (mean("dep1") <= p["depth_z"]))
            else:
                s = _th(-F.zr(h) if twin else mean(f"b{p['band']}"), p["z"] if thr is None else thr, hr)
                if p.get("flow") == "agree":
                    s = np.where(s * F.zi(h) >= 0, s, 0)
                elif p.get("flow") == "against":
                    s = np.where(s * F.zi(h) <= -1, s, 0)
        else:
            raise ValueError(fam)
    s = np.asarray(s, np.int8)
    if v["sides"] == "LONG":
        s = np.where(s > 0, s, 0).astype(np.int8)
    return {"sig": s, **out}


def _avg(x: np.ndarray, n: int) -> np.ndarray:
    ok = np.isfinite(x)
    k, s = rsum(ok.astype(float), n), rsum(np.where(ok, x, 0.0), n)
    with np.errstate(all="ignore"):
        return np.where(k >= 0.75 * n, s / k, np.nan)


# ------------------------------------------------------------------------------------------------- SLOW (daily)

def _daily_z(x: np.ndarray, n: int = 180, least: int = 90) -> np.ndarray:
    out = np.full(len(x), np.nan)
    for t in range(1, len(x)):
        w = x[max(0, t - n):t]
        w = w[np.isfinite(w)]
        if len(w) >= least and w.std() > 1e-12:
            out[t] = (x[t] - w.mean()) / w.std()
    return out


def slow_states(d: dict, v: dict, twin: bool = False) -> list[np.ndarray]:
    """One daily state array (+1/0/-1 after the close of the day) per lookback of the variant."""
    if d["lo"] % 288:
        raise ValueError("SLOW needs whole UTC days")
    n = len(d["c"]) // 288
    q, b = d["qv"][:n * 288].reshape(n, 288).sum(1), d["tbq"][:n * 288].reshape(n, 288).sum(1)
    c = d["c"][287::288][:n]
    out = []
    for L in v["params"]["L_d"]:
        sq = rsum(q, L)
        with np.errstate(all="ignore"):
            x = np.log(c) - lag(np.log(c), L) if twin else np.where((sq > 0) & np.isfinite(lag(c, L)), (2 * rsum(b, L) - sq) / sq, np.nan)
        f, st, cur = _daily_z(x), np.zeros(n, np.int8), 0
        for t in range(n):
            if not np.isfinite(f[t]) or cur * f[t] < 0:
                cur = 0
            if np.isfinite(f[t]) and abs(f[t]) >= v["params"]["enter"]:
                cur = 1 if f[t] > 0 else -1
            st[t] = cur
        if v["params"].get("price_filter"):
            sma = rsum(np.nan_to_num(c), 20) / 20
            sma[np.isnan(lag(c, 19))] = np.nan
            with np.errstate(invalid="ignore"):
                st = np.where(np.sign(c - sma) == st, st, 0).astype(np.int8)
        if v["sides"] == "LONG":
            st = np.where(st > 0, st, 0).astype(np.int8)
        out.append(st)
    return out


def slow_signal(st: np.ndarray, n_rows: int) -> dict:
    """Daily states as 5m signals at the last candle of each day; exit when the state leaves the position's side."""
    s = np.zeros(n_rows, np.int8)
    k = np.arange(len(st)) * 288 + 287
    s[k] = st
    xl, xs = np.zeros(n_rows, bool), np.zeros(n_rows, bool)
    xl[k], xs[k] = st <= 0, st >= 0
    return {"sig": s, "xl": xl, "xs": xs}
