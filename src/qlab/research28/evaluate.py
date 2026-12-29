"""Portfolio runs, price twins, null and the development gate of research 28 (prereg §8)."""

from datetime import timedelta

import numpy as np

from qlab.research28 import engine as G, flow as F, setup as S, xs as X

SLEEVES = {"T10": 10, "MAJ": 2, "M5": 5}
MIN_TRADES = {"T10": 100, "MAJ": 60, "M5": 60}
DELAY = {"SLOW": 12, "XS": 1}                               # 5m rows (days for XS); other families 3 rows = 15 min
N_RND = 1000


def ann(x: np.ndarray) -> float:
    sd = x.std(ddof=1)
    return float(x.mean() / sd * np.sqrt(365)) if sd > 0 else 0.0


class Study:
    """Data, features and weights of one universe for one block's development period."""

    def __init__(self, block: str, uni: str, data: dict):
        self.block, self.uni, self.n = block, uni, SLEEVES[uni]
        self.a = {s: G.Asset(d, F.vol_weight(d)) for s, d in data.items()}
        self.f = {s: F.Feat(d) for s, d in data.items()}
        d = next(iter(data.values()))
        self.s0, self.rows, lo = d["s0"], len(d["c"]), d["lo"]
        days = np.datetime64(S.GRID0) + np.arange(lo // 288, (lo + self.rows) // 288)
        mo = days.astype("datetime64[M]").astype(int)
        self.months = mo - mo.min()
        self.days = days[self.s0 // 288:]

    def books(self, v: dict, twin=False, thr=None, delay=0) -> dict[str, list[dict]]:
        out = {}
        for s, a in self.a.items():
            if v["family"] == "SLOW":
                sts = F.slow_states(a.d, v, twin)
                bs = [a.trades(F.slow_signal(st, self.rows), None, delay) for st in sts]
                for b in bs:
                    b["w"] = b["w"] / len(bs)
                out[s] = bs
            else:
                out[s] = [a.trades(F.signals(self.f[s], v, twin, thr), v["hold_h"], delay)]
        return out

    def daily(self, books: dict, cost=G.COST, only=None) -> tuple[np.ndarray, dict]:
        day, tr = np.zeros(len(self.days)), {}
        for s, bs in books.items():
            if only is None or s in only:
                tr[s] = np.concatenate([self.a[s].pnl(b, day, cost) for b in bs])
        return day / self.n, tr

    def count(self, v, twin, thr) -> int:
        return sum(len(b["e"]) for bs in self.books(v, twin, thr).values() for b in bs)

    def twin_threshold(self, v: dict, n: int) -> float | None:
        """Threshold of the price twin with the event count closest to n (bisection; None where not matched)."""
        if v["family"] not in F.MATCHED:
            return None
        lo, hi, best = 0.05, 8.0, (10 ** 9, 1.0)
        for _ in range(16):
            t = (lo + hi) / 2
            m = self.count(v, True, t)
            best = min(best, (abs(m - n), t))
            if m == n:
                break
            lo, hi = (t, hi) if m > n else (lo, t)
        return best[1]

    def null(self, v: dict, books: dict, n: int = N_RND, seed0: int = 0) -> np.ndarray:
        out = np.empty(n)
        if v["family"] == "SLOW":                           # one circular shift (>= 30 days) of all states per run
            first, L = self.s0 // 288, len(self.days)
            sts = {s: F.slow_states(a.d, v) for s, a in self.a.items()}
            for i in range(n):
                k = int(np.random.default_rng(seed0 + i).integers(30, L - 30))
                bs = {}
                for s, a in self.a.items():
                    bs[s] = []
                    for st in sts[s]:
                        z = st.copy()
                        z[first:] = np.roll(st[first:], k)
                        b = a.trades(F.slow_signal(z, self.rows), None)
                        b["w"] = b["w"] / len(sts[s])
                        bs[s].append(b)
                out[i] = ann(self.daily(bs)[0])
            return out
        pools = {s: a.pool(self.months) for s, a in self.a.items()}
        occ = np.zeros(self.rows // 12 + 2, bool)
        act = [s for s in books if len(books[s][0]["e"])]
        for i in range(n):
            bs = {s: [G.random_book(self.a[s], books[s][0], self.months, pools[s], (seed0 + i) * 1000 + j, occ)]
                  for j, s in enumerate(act)}
            out[i] = ann(self.daily(bs)[0])
        return out


def summary(day: np.ndarray, days: np.ndarray, trades: np.ndarray | None = None) -> dict:
    eq = np.cumsum(day)
    y = days.astype("datetime64[Y]").astype(int) + 1970
    out = {"sharpe": ann(day), "ann_ret": float(day.mean() * 365), "ann_vol": float(day.std(ddof=1) * np.sqrt(365)),
           "max_dd": float((np.maximum.accumulate(np.maximum(eq, 0)) - eq).max()),
           "by_year": {int(k): round(ann(day[y == k]), 3) for k in np.unique(y)}}
    if trades is not None:
        out |= {"n": int(len(trades)), "mean_net_bps": float(trades.mean() * 1e4) if len(trades) else None}
    return out


def run_variant(st: Study, v: dict) -> tuple[dict, dict, np.ndarray, np.ndarray]:
    """All development numbers of one event/SLOW variant except the null. Returns (row, books, daily, twin daily)."""
    b = st.books(v)
    day, tr = st.daily(b)
    t = np.concatenate(list(tr.values()))
    side = np.concatenate([x["s"] for bs in b.values() for x in bs])
    w = np.concatenate([x["w"] for bs in b.values() for x in bs])
    gross = np.concatenate(list(st.daily(b, 0.0)[1].values()))
    thr = st.twin_threshold(v, len(t))
    tb = st.books(v, True, thr)
    tday, ttr = st.daily(tb)
    row = summary(day, st.days, t) | {
        "id": v["id"], "family": v["family"], "direction": v["direction"], "universe": v["universe"],
        "sharpe_x2": ann(st.daily(b, 2 * G.COST)[0]),
        "sharpe_delay": ann(st.daily(st.books(v, delay=DELAY.get(v["family"], 3)))[0]),
        "sharpe_gross": ann(st.daily(b, 0.0)[0]),
        "gross_bps_notional": float(gross.sum() / w.sum() * 1e4) if len(w) else None,
        "n_long": int((side > 0).sum()),
        "long_net_bps": float(t[side > 0].mean() * 1e4) if (side > 0).any() else None,
        "short_net_bps": float(t[side < 0].mean() * 1e4) if (side < 0).any() else None,
        "twin": {"thr": thr, "n": int(sum(len(x) for x in ttr.values())), "sharpe": ann(tday)}}
    return row, b, day, tday


def run_xs(p: dict, vs: list[dict], start: int, end: int) -> dict:
    """{id: (row, daily, twin daily)} of the XS family."""
    out, days = {}, p["days"][start:end]
    ret = {L: X.scores(p, {"params": {"L_d": L}}, True) for L in {v["params"]["L_d"] for v in vs}}
    for v in vs:
        L = v["params"]["L_d"]
        sc = X.scores(p, v)
        kw = dict(member=p["member"], start=start, end=end, ret_l=ret[L])
        day, n = X.run(p, v, sc, **kw)
        plain = v | {"params": v["params"] | {"residual": False}}
        tday, _ = X.run(p, plain, ret[L], **kw)
        out[v["id"]] = (summary(day, days) | {
            "id": v["id"], "family": "XS", "direction": v["direction"], "universe": "T20", "n": n,
            "sharpe_x2": ann(X.run(p, v, sc, cost_mult=2.0, **kw)[0]), "sharpe_delay": ann(X.run(p, v, sc, delay=1, **kw)[0]),
            "sharpe_gross": ann(X.run(p, v, sc, cost_mult=0.0, **kw)[0]), "twin": {"thr": None, "n": n, "sharpe": ann(tday)}},
            day, tday, sc, ret[L])
    return out


def null_xs(p: dict, v: dict, sc, ret_l, start: int, end: int, n: int = N_RND) -> np.ndarray:
    N = p["c"].shape[1]
    return np.array([ann(X.run(p, v, sc, p["member"], start, end, ret_l=ret_l, key=np.random.default_rng(i).random(N))[0])
                     for i in range(n)])


def least(v: dict) -> int:
    return 50 if v["family"] == "XS" else 60 if v["family"] == "SLOW" else MIN_TRADES[v["universe"]]


def select(rows: list[dict], vs: list[dict]) -> str | None:
    """P_f: highest development Sharpe among variants with enough trades; ties -> first id."""
    ok = [r for r, v in zip(rows, vs) if r["n"] >= least(v)]
    return max(ok, key=lambda r: r["sharpe"])["id"] if ok else None


def gate(row: dict, fam: list[dict], p_rnd: float) -> dict:
    same = [r for r in fam if r["direction"] == row["direction"]]
    g = {"cost_x2": row["sharpe_x2"] > 0, "beats_random": p_rnd < 0.05, "beats_twin": row["sharpe"] > row["twin"]["sharpe"],
         "plateau": sum(r["sharpe"] > 0 for r in same) >= len(same) / 2}
    return g | {"pass": all(g.values()), "n_same_direction": len(same)}


def daily_panel(block: str = "A") -> tuple[dict, int, int]:
    """Daily matrices of all eligible perps cut at the end of development, plus PIT T20 membership."""
    first, last = S.DEV[block]
    S.check_dev(block, S.GRID0, last)
    return _panel(first, last)


def daily_panel_final(methodology: str, commit: str) -> tuple[dict, int, int]:
    S.vault("A").check_final_session(methodology, S.SNAP, commit)
    return _panel(*S.HOLDOUT["A"])


def _panel(first, last) -> tuple[dict, int, int]:
    z = np.load(S.R28 / "perp_1d.npz")
    end = (last - S.GRID0).days + 1
    p = {k: z[k][:end].astype(float) for k in ("o", "c", "qv", "tbq", "fund")}
    return finish_panel(p, [str(s) for s in z["symbols"]]), (first - S.GRID0).days, end


def finish_panel(p: dict, syms: list[str], mem: dict | None = None) -> dict:
    T, N = p["c"].shape
    px = p["o"].copy()
    for t in range(1, T):                                   # no candle: marked at the last close
        px[t] = np.where(np.isfinite(px[t]), px[t], np.where(np.isfinite(p["c"][t - 1]), p["c"][t - 1], px[t - 1]))
    nxt = np.vstack([px[1:], np.where(np.isfinite(p["c"][-1]), p["c"][-1], px[-1])])
    with np.errstate(all="ignore"):
        p["ret_oo"] = np.nan_to_num(nxt / px - 1)
    p["fund"] = np.nan_to_num(p["fund"])
    p["syms"] = syms
    p["days"] = np.datetime64(S.GRID0) + np.arange(T)
    mem = S.members(20) if mem is None else mem
    ix = {s: i for i, s in enumerate(syms)}
    p["member"] = [np.array([ix[s] for s in mem.get((S.GRID0 + timedelta(t)).strftime("%Y-%m"), []) if s in ix], int)
                   for t in range(T)]
    return p


# ------------------------------------------------------------------------------------------- holdout (prereg §8)

def week_ci(trades: np.ndarray, weeks: np.ndarray, n: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Mean net trade and its 90 % interval; whole entry weeks are resampled together."""
    u, inv = np.unique(weeks, return_inverse=True)
    s, k = np.bincount(inv, trades), np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    b = np.empty(n)
    for i in range(0, n, 500):
        c = rng.integers(len(u), size=(min(500, n - i), len(u)))
        b[i:i + len(c)] = s[c].sum(1) / k[c].sum(1)
    return float(trades.mean()), float(np.quantile(b, 0.05)), float(np.quantile(b, 0.95))


def block_index(n: int, m: int, block: float, rng) -> np.ndarray:
    """(m, n) stationary-bootstrap indices with mean block length `block`."""
    st = rng.random((m, n)) < 1 / block
    st[:, 0] = True
    pos = np.where(st, np.arange(n), 0)
    last = np.maximum.accumulate(pos, 1)
    first = np.take_along_axis(rng.integers(n, size=(m, n)), last, 1)
    return (first + np.arange(n) - last) % n


def mean_ci(x: np.ndarray, n: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    b = np.concatenate([x[block_index(len(x), 500, 21, rng)].mean(1) for _ in range(n // 500)])
    return float(x.mean()), float(np.quantile(b, 0.05)), float(np.quantile(b, 0.95))


def alpha(y: np.ndarray, x: np.ndarray, n: int = 10_000, seed: int = 0) -> dict:
    """Intercept of y on x (annualised) and the one-sided bootstrap p-value P(alpha* <= 0)."""
    def fit(a, b):
        ma, mb = a.mean(-1, keepdims=True), b.mean(-1, keepdims=True)
        beta = ((a - ma) * (b - mb)).sum(-1) / np.maximum(((b - mb) ** 2).sum(-1), 1e-18)
        return ma[..., 0] - beta * mb[..., 0], beta
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n // 500):
        i = block_index(len(y), 500, 21, rng)
        bs.append(fit(y[i], x[i])[0])
    a, be = fit(y, x)
    return {"alpha_ann": float(a * 365), "beta": float(be), "p": float((1 + (np.concatenate(bs) <= 0).sum()) / (1 + n))}


def criteria(v: dict, m: dict, holm_p: float) -> dict:
    """The seven holdout criteria of prereg §8 from the measurements `m` of one P_f."""
    return {"1_mean_ci": m["sharpe"] > 0 and m["mean_ci90"][1] > 0, "2_random_holm": m["p_rnd"] <= holm_p,
            "3_cost_x2": m["sharpe_x2"] > 0, "4_delay": m["sharpe_delay"] > 0, "5_halves": min(m["halves"]) > 0,
            "6_alpha_vs_twin": m["alpha"]["alpha_ann"] > 0 and m["alpha"]["p"] < 0.10, "7_breadth": m["breadth"]["ok"]}


def holm(p: dict[str, float], level: float = 0.05) -> dict[str, float]:
    """Threshold per family; after the first failure every larger p fails (threshold 0)."""
    out, alive = {}, True
    for i, f in enumerate(sorted(p, key=p.get)):
        t = level / (len(p) - i)
        alive = alive and p[f] <= t
        out[f] = t if alive else 0.0
    return out


def measure_event(st: Study, v: dict, thr: float | None, half: np.datetime64, n_rnd: int) -> dict:
    b = st.books(v)
    day, tr = st.daily(b)
    t = np.concatenate([tr[s] for s in b])
    ent = np.concatenate([x["e"] for s in b for x in b[s]])
    side = np.concatenate([x["s"] for s in b for x in b[s]])
    w = np.concatenate([x["w"] for s in b for x in b[s]])
    gross = np.concatenate(list(st.daily(b, 0.0)[1].values()))
    tday, ttr = st.daily(st.books(v, True, thr))
    rnd = st.null(v, b, n_rnd)
    day_of = ent // 288 + (st.days[0] - np.datetime64("1970-01-01")).astype(int) - st.s0 // 288
    tot = {s: float(x.sum()) for s, x in tr.items()}
    if st.uni == "MAJ":
        per = {s: float(x.mean()) if len(x) else 0.0 for s, x in tr.items()}
        breadth = {"mean_trade_bps": {s: x * 1e4 for s, x in per.items()}, "ok": min(per.values()) > 0}
    else:
        best = max(tot, key=tot.get)
        sr = ann(st.daily(b, only=set(b) - {best})[0])
        breadth = {"without": best, "sharpe": sr, "ok": sr > 0}
    sr = ann(day)
    return summary(day, st.days, t) | {
        "mean_ci90": week_ci(t, (day_of + 3) // 7), "p_rnd": float((1 + (rnd >= sr).sum()) / (1 + n_rnd)),
        "rnd_median": float(np.median(rnd)), "sharpe_x2": ann(st.daily(b, 2 * G.COST)[0]),
        "sharpe_delay": ann(st.daily(st.books(v, delay=DELAY.get(v["family"], 3)))[0]), "sharpe_gross": ann(st.daily(b, 0.0)[0]),
        "gross_bps_notional": float(gross.sum() / w.sum() * 1e4),
        "halves": [ann(day[st.days < half]), ann(day[st.days >= half])], "alpha": alpha(day, tday), "breadth": breadth,
        "twin": {"thr": thr, "n": int(sum(map(len, ttr.values()))), "sharpe": ann(tday)},
        "long": {"n": int((side > 0).sum()), "net_bps": float(t[side > 0].mean() * 1e4) if (side > 0).any() else None},
        "short": {"n": int((side < 0).sum()), "net_bps": float(t[side < 0].mean() * 1e4) if (side < 0).any() else None},
        "_day": day, "_twin": tday}


def measure_xs(p: dict, v: dict, start: int, end: int, half: np.datetime64, n_rnd: int) -> dict:
    row, day, tday, sc, rl = run_xs(p, [v], start, end)[v["id"]]
    days = p["days"][start:end]
    con = np.zeros((end - start, p["c"].shape[1]))
    X.run(p, v, sc, p["member"], start, end, ret_l=rl, contrib=con)
    best = int(con.sum(0).argmax())
    sr = ann(day - con[:, best])
    rnd = null_xs(p, v, sc, rl, start, end, n_rnd)
    return row | {"mean_ci90": mean_ci(day), "p_rnd": float((1 + (rnd >= row["sharpe"]).sum()) / (1 + n_rnd)),
                  "rnd_median": float(np.median(rnd)), "halves": [ann(day[days < half]), ann(day[days >= half])],
                  "alpha": alpha(day, tday), "breadth": {"without": p["syms"][best], "sharpe": sr, "ok": sr > 0},
                  "_day": day, "_twin": tday}
