"""Grid evaluation of one book on one stage: variants, B_HTF, B_RND, B_NOHTF, metrics (prereg §5, §8, §9)."""

from dataclasses import dataclass

import numpy as np

from qlab.research25 import engine, features
from qlab.research25.data import Book

N_RANDOM = 500


@dataclass(frozen=True)
class Variant:
    h: str
    c: str
    s: str
    e: str
    R: float

    @property
    def key(self) -> str:
        r = f"_R{self.R:g}" if self.e in ("E0", "E1", "E2", "E10") else ""
        return f"{self.h}_{self.c}_{self.s}_{self.e}{r}"


GRID = tuple(Variant(h, c, s, e, R) for h in features.H_KINDS_V1 for c in features.C_KINDS_V1
             for s in features.S_KINDS_V1 for e, R in engine.EXIT_SCHEMES_V1)
_V1 = set(GRID)
GRID_X = tuple(v for v in (Variant(h, c, s, e, R) for h in features.H_KINDS for c in features.C_KINDS
                           for s in features.S_KINDS for e, R in engine.EXIT_SCHEMES) if v not in _V1)
BY_KEY = {v.key: v for v in GRID + GRID_X}


def hold(book: Book, v: Variant) -> int:
    """Holding period of a variant in 1h bars: t_long for E6-E9, else t_max."""
    return book.t_long if v.e in engine.LONG_SCHEMES else book.t_max


def exit_arrays(a: "Asset", h_kind: str | None) -> tuple[np.ndarray, np.ndarray]:
    """(xoff, fclose) of an asset: regime off at close t (used by E6/E8; none without H), forced close bars."""
    n = len(a.bars["c"])
    xoff = ~(a.feats.regime[h_kind] & a.feats.avail) if h_kind else np.zeros(n, bool)
    return xoff, a.bars.get("fclose", np.zeros(n, bool))


@dataclass
class Asset:
    name: str
    bars: dict[str, np.ndarray]
    feats: features.Features
    entry_ok: np.ndarray
    in_window: np.ndarray


def prepare(book: Book, data: dict[str, dict[str, np.ndarray]], window: tuple) -> list[Asset]:
    lo, hi = np.datetime64(window[0], "D"), np.datetime64(window[1], "D")
    out = []
    for name in book.assets:
        b = data[name]
        f = features.compute(b, book.sigma_window)
        ok = features.entry_mask(b, lo, hi, b.get("blackout"))
        out.append(Asset(name, b, f, ok, (b["date"] >= lo) & (b["date"] <= hi)))
    return out


def calendar(assets: list[Asset], book: Book, window: tuple) -> np.ndarray:
    """Days of the book's return series: every calendar day (crypto) or every trading day seen (RTH)."""
    lo, hi = np.datetime64(window[0], "D"), np.datetime64(window[1], "D")
    if book.periods_per_year == 365:
        last = max(a.bars["date"][a.in_window].max() for a in assets)
        return np.arange(lo, min(hi, last) + 1)
    return np.unique(np.concatenate([a.bars["date"][a.in_window] for a in assets]))


def daily(pnl_by_asset: list[np.ndarray], assets: list[Asset], days: np.ndarray) -> np.ndarray:
    """Book daily return = sum over assets of in-window bar P&L of the day / number of assets (1/N sleeves)."""
    out = np.zeros(len(days))
    for p, a in zip(pnl_by_asset, assets):
        d = a.bars["date"][a.in_window]
        idx = np.searchsorted(days, d)
        np.add.at(out, idx, p[a.in_window])
    return out / len(assets)


def metrics(r: np.ndarray, ppy: int) -> dict:
    sd = r.std(ddof=1)
    eq = np.cumprod(1 + r)
    years = len(r) / ppy
    return {"sharpe": float(r.mean() / sd * np.sqrt(ppy)) if sd > 0 else 0.0,
            "cagr": float(eq[-1] ** (1 / years) - 1) if years > 0 and eq[-1] > 0 else -1.0,
            "max_dd": float((1 - eq / np.maximum.accumulate(eq)).max()),
            "total": float(eq[-1] - 1)}


def run_trades(assets: list[Asset], v: Variant, cost: float, t_max: int, use_h: bool = True,
               sig_masks: list[np.ndarray] | None = None, delay: int = 0):
    """All trades of a variant on all assets -> (per-asset trade dicts, per-asset per-bar P&L).

    `sig_masks` (layer 2 ML) drops signal bars before position blocking, so a skipped signal frees the slot."""
    trades, pnls = [], []
    sch = engine.SCHEMES[v.e]
    for ai, a in enumerate(assets):
        b = a.bars
        t, stop = features.signals(a.feats, b, v.h if use_h else None, v.c, v.s, a.entry_ok)
        if sig_masks is not None:
            keep = sig_masks[ai][t]
            t, stop = t[keep], stop[keep]
        if delay:                                  # robustness: fill one bar later, same stop (prereg §11)
            keep = t + delay + 1 < len(b["c"])
            t, stop = t[keep] + delay, stop[keep]
        xoff, fclose = exit_arrays(a, v.h if use_h else None)
        te, tx, net, gross, risk, rsn, k, pnl = engine.run_signals(
            b["o"], b["h"], b["l"], b["c"], b["fund"], xoff, fclose, t, stop, a.feats.atr, sch, v.R, t_max, cost)
        trades.append({"entry": te, "exit": tx, "net": net, "gross": gross, "risk": risk, "reason": rsn,
                       "k_atr": k})
        pnls.append(pnl)
    return trades, pnls


class RandomPools:
    """Concatenated bars of the book and, per H kind, the pools of random signal bars per (asset, month)."""

    def __init__(self, assets: list[Asset]):
        cat = lambda k: np.concatenate([a.bars[k] for a in assets]).astype(float)  # noqa: E731
        self.o, self.h, self.l, self.c, self.fund = (cat(k) for k in ("o", "h", "l", "c", "fund"))
        self.atr = np.concatenate([a.feats.atr for a in assets])
        lens = [len(a.bars["c"]) for a in assets]
        self.offset = np.r_[0, np.cumsum(lens)[:-1]].astype(np.int64)
        self.asset_end = np.concatenate([np.full(n, off + n, np.int64) for off, n in zip(self.offset, lens)])
        self.month = [a.bars["date"].astype("datetime64[M]").astype(np.int64) for a in assets]
        self.assets = assets
        self.fclose = np.concatenate([exit_arrays(a, None)[1] for a in assets])
        self._pools: dict[str, tuple] = {}
        self._xoff: dict[str, np.ndarray] = {}

    def xoff(self, h_kind: str) -> np.ndarray:
        if h_kind not in self._xoff:
            self._xoff[h_kind] = np.concatenate([exit_arrays(a, h_kind)[0] for a in self.assets])
        return self._xoff[h_kind]

    def cell(self, ai: int, t: np.ndarray) -> np.ndarray:
        return ai * 100_000 + self.month[ai][t]

    def pools(self, h_kind: str):
        if h_kind not in self._pools:
            bars, cells = [], []
            for ai, a in enumerate(self.assets):
                ok = a.feats.regime[h_kind] & a.feats.avail & a.entry_ok & np.isfinite(a.feats.atr)
                t = np.flatnonzero(ok)
                bars.append(t + self.offset[ai])
                cells.append(self.cell(ai, t))
            bars, cells = np.concatenate(bars), np.concatenate(cells)
            order = np.argsort(cells, kind="stable")
            bars, cells = bars[order], cells[order]
            ucell, start, count = np.unique(cells, return_index=True, return_counts=True)
            self._pools[h_kind] = (bars.astype(np.int64), ucell, start.astype(np.int64), count.astype(np.int64))
        return self._pools[h_kind]

    def null(self, v: Variant, trades: list[dict], cost: float, t_max: int, n_runs: int = N_RANDOM) -> np.ndarray:
        """Mean net trade of each of `n_runs` random books (seed r for run r)."""
        pool, ucell, start, count = self.pools(v.h)
        cells, ks = [], []
        for ai, tr in enumerate(trades):
            cells.append(self.cell(ai, tr["entry"] - 1))
            ks.append(tr["k_atr"])
        cells, ks = np.concatenate(cells), np.concatenate(ks)
        if len(cells) == 0:
            return np.full(n_runs, np.nan)
        ci = np.searchsorted(ucell, cells)
        if not np.all(ucell[ci] == cells):
            raise RuntimeError("a trade's own signal bar is missing from its random pool")
        u = np.stack([np.random.default_rng(r).random(len(cells)) for r in range(n_runs)])
        return engine.random_means(self.o, self.h, self.l, self.c, self.fund, self.xoff(v.h), self.fclose,
                                   self.atr, self.asset_end, pool, start, count, ci.astype(np.int64), ks, u,
                                   engine.SCHEMES[v.e], v.R, t_max, cost)


def summarize(trades: list[dict], assets: list[Asset]) -> dict:
    net = np.concatenate([t["net"] for t in trades])
    risk = np.concatenate([t["risk"] for t in trades])
    rsn = np.concatenate([t["reason"] for t in trades])
    hold = np.concatenate([t["exit"] - t["entry"] + 1 for t in trades])
    n = len(net)
    return {"trades": n,
            "mean_trade": float(net.mean()) if n else float("nan"),
            "median_trade": float(np.median(net)) if n else float("nan"),
            "win_rate": float((net > 0).mean()) if n else float("nan"),
            "mean_R": float((net / risk).mean()) if n else float("nan"),
            "mean_hold_bars": float(hold.mean()) if n else float("nan"),
            "reasons": {name: int((rsn == code).sum()) for name, code in
                        (("stop", engine.R_STOP), ("target", engine.R_TARGET), ("time", engine.R_TIME),
                         ("trail", engine.R_TRAIL), ("breakeven", engine.R_BE), ("end", engine.R_END),
                         ("regime", engine.R_REGIME), ("forced", engine.R_FORCED))},
            "per_asset": {a.name: {"trades": len(t["net"]),
                                   "mean_trade": float(t["net"].mean()) if len(t["net"]) else None}
                          for a, t in zip(assets, trades)}}


def htf_pnls(assets: list[Asset], hk: str, cost: float) -> tuple[list[np.ndarray], int]:
    """B_HTF(H) per-bar P&L of every asset (flat over the STOCKS earnings blackout, prereg §8)."""
    pnls, trips = [], 0
    for a in assets:
        b = a.bars
        on = a.feats.regime[hk] & a.feats.avail
        if "blackout_hold" in b:
            on = on & ~b["blackout_hold"]
        p, n = engine.regime_pnl(b["o"].astype(float), b["c"].astype(float), b["fund"].astype(float),
                                 on, a.entry_ok, cost)
        pnls.append(p)
        trips += n
    return pnls, trips


def htf_benchmarks(assets: list[Asset], book: Book, days: np.ndarray, cost: float) -> dict:
    out = {}
    for hk in features.H_KINDS:
        pnls, trips = htf_pnls(assets, hk, cost)
        r = daily(pnls, assets, days)
        out[hk] = {**metrics(r, book.periods_per_year), "round_trips": int(trips),
                   "exposure": float(np.mean([(a.feats.regime[hk] & a.feats.avail)[a.in_window].mean()
                                              for a in assets]))}
    return out


def hold_benchmark(assets: list[Asset], book: Book, days: np.ndarray) -> dict:
    pnls = []
    for a in assets:
        c = a.bars["c"].astype(float)
        p = np.r_[0.0, c[1:] / c[:-1] - 1]
        pnls.append(p)
    return metrics(daily(pnls, assets, days), book.periods_per_year)


def dev_gate(r: dict, htf: dict) -> dict:
    """Dev gate of prereg §9.5 (layer-2 variants follow the same rule against B_HTF of their own period)."""
    return {"sharpe>0": r["sharpe"] > 0, "obchodů>=100": r["trades"] >= 100, "průměr>0": r["mean_trade"] > 0,
            "Sharpe>B_HTF": r["sharpe"] > htf[r["h"]]["sharpe"], "B_RND p<=0,10": r.get("rnd_p", 1.0) <= 0.10,
            "průměr>B_NOHTF": r["mean_trade"] > r["nohtf"]["mean_trade"]}


def evaluate_variant(assets: list[Asset], book: Book, days: np.ndarray, pools: "RandomPools", v: Variant,
                     n_runs: int = N_RANDOM, noh: dict | None = None,
                     sig_masks: list[np.ndarray] | None = None) -> dict:
    """One variant with B_RND and B_NOHTF (B_NOHTF is cached per (C, S, E, R) in `noh`)."""
    tm = hold(book, v)
    trades, pnls = run_trades(assets, v, book.cost, tm, sig_masks=sig_masks)
    r = daily(pnls, assets, days)
    _, pnl2 = run_trades(assets, v, 2 * book.cost, tm, sig_masks=sig_masks)
    r2 = daily(pnl2, assets, days)
    row = {"key": v.key, "h": v.h, "c": v.c, "s": v.s, "e": v.e, "R": v.R,
           **summarize(trades, assets), **metrics(r, book.periods_per_year),
           "sharpe_cost2": metrics(r2, book.periods_per_year)["sharpe"],
           "halves": {}}
    rnd = pools.null(v, trades, book.cost, tm, n_runs)
    if row["trades"]:
        row["rnd_median"] = float(np.nanmedian(rnd))
        row["rnd_p95"] = float(np.nanquantile(rnd, 0.95))
        row["rnd_p"] = float((1 + np.sum(rnd >= row["mean_trade"])) / (1 + n_runs))
    noh = {} if noh is None else noh
    nk = (v.c, v.s, v.e, v.R)
    if nk not in noh:
        tn, _ = run_trades(assets, v, book.cost, tm, use_h=False)
        s = summarize(tn, assets)
        noh[nk] = {"trades": s["trades"], "mean_trade": s["mean_trade"]}
    row["nohtf"] = noh[nk]
    return row


def evaluate_grid(book: Book, data: dict, window: tuple, variants=GRID, n_runs: int = N_RANDOM,
                  progress=None) -> dict:
    """Every variant with its controls. B_NOHTF is computed once per (C, S, E, R)."""
    assets = prepare(book, data, window)
    days = calendar(assets, book, window)
    pools = RandomPools(assets)
    noh: dict[tuple, dict] = {}
    rows = []
    for i, v in enumerate(variants):
        row = evaluate_variant(assets, book, days, pools, v, n_runs, noh)
        rows.append(row)
        if progress:
            progress(i, v, row)
    return {"book": book.name, "window": [str(window[0]), str(window[1])], "days": len(days),
            "assets": list(book.assets), "variants": rows,
            "htf": htf_benchmarks(assets, book, days, book.cost),
            "htf_cost2": {k: v["sharpe"] for k, v in htf_benchmarks(assets, book, days, 2 * book.cost).items()},
            "hold": hold_benchmark(assets, book, days)}
