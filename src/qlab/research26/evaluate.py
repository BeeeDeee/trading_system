"""Evaluation of research 26 (prereg §4-§7): configurations, robustness, criteria. Pure functions of a data bundle.

The bundle (`Bundle`) holds US trading days, the US T-bill, SPY/IEF total returns, the BTC benchmark and a
`stream(name, variant)` callable. The real bundle comes from `sleeves.Builder`, the smoke bundle from `synthetic`.
"""

import zlib
from dataclasses import dataclass
from datetime import date
from typing import Callable

import numpy as np

from qlab.research19 import evaluate as EV
from qlab.research26 import combine as CB, sleeves as SL
from qlab.validation.metrics import max_drawdown
from qlab.validation.stats import deflated_sharpe

SEED = 26
BLOCK = 21
REPS = 10_000
N_RANDOM_W = 2000
N_FUTURE = 5000
ANN = 252
CUM_N_PRIOR = 34          # research 19 configurations (prereg §7)

WINDOWS = {"S4": (date(2020, 5, 1), date(2026, 8, 31)), "SC": (date(2020, 5, 1), date(2026, 8, 31)),
           "SE": (date(2007, 7, 2), date(2026, 9, 25)), "S3": (date(2019, 1, 2), date(2026, 8, 31))}
SETS = {"S4": ("TF_E", "MR_E", "TF_C", "EV_C"), "SE": ("TF_E", "MR_E"), "SC": ("TF_C", "EV_C"),
        "S3": ("TF_C", "TF_E", "MR_E")}
SCHEMES = {"S4": ("EW", "IV", "ERC", "VT10", "VT6"), "SE": ("EW", "IV", "ERC", "VT10", "STACK", "TILT"),
           "SC": ("EW", "ERC"), "S3": ("EW", "ERC")}
PRIMARY = {"P1": ("S4", "ERC"), "P2": ("SE", "ERC")}
CRISES = {"2008": (date(2008, 1, 1), date(2008, 12, 31)), "covid": (date(2020, 2, 19), date(2020, 4, 30)),
          "may2021": (date(2021, 5, 1), date(2021, 5, 31)), "2022": (date(2022, 1, 1), date(2022, 12, 31)),
          "ftx": (date(2022, 11, 1), date(2022, 11, 30))}


def plan() -> list[dict]:
    """All combination configurations (counted, N = 15)."""
    return [{"id": f"{s}/{k}", "set": s, "scheme": k, "streams": list(SETS[s]), "window": [str(x) for x in WINDOWS[s]],
             "primary": next((p for p, v in PRIMARY.items() if v == (s, k)), None)}
            for s in SETS for k in SCHEMES[s]]


@dataclass
class Bundle:
    us_dates: np.ndarray
    us_cash: np.ndarray
    spy: np.ndarray
    ief: np.ndarray
    btc: SL.Stream
    stream: Callable[[str, str], SL.Stream]
    spy_above: np.ndarray        # SPY close > SMA200 at the close of each US day


# --------------------------------------------------------------------------------------------- metrics
def span(dates: np.ndarray, per: tuple[date, date]) -> slice:
    return slice(int(np.searchsorted(dates, np.datetime64(per[0], "D"))),
                 int(np.searchsorted(dates, np.datetime64(per[1], "D"), side="right")))


def maxdd(x: np.ndarray, cash: np.ndarray) -> float:
    return float(max_drawdown(np.cumprod(1.0 + np.asarray(x, float) + cash))[0])


def sharpe(x) -> float:
    return EV.sharpe_ann(x, ANN)


def yearly(x: np.ndarray, dates: np.ndarray, min_days: int = 60) -> dict:
    y = dates.astype("datetime64[Y]").astype(int) + 1970
    return {int(k): float(np.prod(1.0 + x[y == k]) - 1.0) for k in np.unique(y) if (y == k).sum() >= min_days}


def thirds(x: np.ndarray) -> list[float]:
    return [sharpe(p) for p in np.array_split(x, 3)]


def describe(x: np.ndarray, cash: np.ndarray, dates: np.ndarray, ci: bool = False) -> dict:
    tot = np.cumprod(1.0 + x + cash)
    years = len(x) / ANN
    out = {"sharpe": sharpe(x), "vol": float(x.std(ddof=1) * np.sqrt(ANN)), "maxdd": maxdd(x, cash),
           "cagr": float(tot[-1] ** (1 / years) - 1), "excess_cagr": float(np.prod(1 + x) ** (1 / years) - 1),
           "thirds": thirds(x), "yearly_excess": yearly(x, dates)}
    if ci:
        _, lo, hi = EV.ci_sharpe(x, ANN, BLOCK, 0.0, reps=REPS, seed=SEED)
        out |= {"sharpe_lo": lo, "sharpe_hi": hi}
    return out


def corr_block(X: np.ndarray, stress: np.ndarray, window: int = 252) -> dict:
    k = X.shape[1]
    iu = np.triu_indices(k, 1)
    C = np.corrcoef(X.T)
    Cs = np.corrcoef(X[stress].T) if stress.sum() > 10 else np.full((k, k), np.nan)
    roll = []
    for t in range(window, len(X) + 1, 21):
        roll.append(np.corrcoef(X[t - window:t].T)[iu].mean())
    return {"matrix": C, "mean": float(C[iu].mean()), "stress_matrix": Cs, "stress_mean": float(np.nanmean(Cs[iu])),
            "n_stress_days": int(stress.sum()), "rolling_mean_min": float(np.nanmin(roll)) if roll else None,
            "rolling_mean_max": float(np.nanmax(roll)) if roll else None}


# --------------------------------------------------------------------------------------------- schemes
class Evaluator:
    def __init__(self, b: Bundle):
        self.b = b
        self.cache: dict[tuple[str, str], np.ndarray] = {}
        self.expo: dict[str, np.ndarray] = {}

    def us(self, name: str, variant: str = "base") -> np.ndarray:
        key = (name, variant)
        if key not in self.cache:
            s = self.b.stream(name, variant)
            self.cache[key] = SL.to_us(s, self.b.us_dates)
            if variant == "base" and s.exposure is not None and name in ("TF_E", "MR_E"):
                self.expo[name] = SL.exposure_to_us(s, self.b.us_dates)
        return self.cache[key]

    def matrix(self, set_: str, swap: dict | None = None, names=None) -> tuple[np.ndarray, np.ndarray, np.ndarray, slice]:
        names = names or SETS[set_]
        sl = span(self.b.us_dates, WINDOWS[set_])
        swap = swap or {}
        X = np.column_stack([self.us(n, swap.get(n, "base"))[sl] for n in names])
        return X, self.b.us_cash[sl], self.b.us_dates[sl], sl

    def combo(self, scheme: str, X, cash, dates, sl, cost_bps=CB.COST_BPS, names=None) -> tuple[np.ndarray, dict]:
        k = X.shape[1]
        info = {}
        if scheme in ("EW", "IV", "ERC", "TILT"):
            fn = {"EW": CB.ew(k), "IV": CB.iv(), "ERC": CB.erc(),
                  "TILT": CB.tilt(self.b.spy_above[sl]) if scheme == "TILT" else None}[scheme]
            x, W = CB.mix(X, cash, dates, fn, cost_bps)
            info["mean_weights"] = W.mean(axis=0)
            return x, info
        if scheme in ("VT10", "VT6"):
            base, W = CB.mix(X, cash, dates, CB.erc(), cost_bps)
            x, L = CB.vol_target(base, dates, 0.10 if scheme == "VT10" else 0.06, cost_bps=cost_bps)
            info |= {"mean_weights": W.mean(axis=0), "mean_leverage": float(L.mean()), "max_leverage": float(L.max())}
            return x, info
        if scheme == "STACK":
            names = names or ("TF_E", "MR_E")
            for n in names:
                self.us(n)
            E = np.column_stack([self.expo[n][sl] for n in names])
            x = CB.stack(X, E)
            info |= {"mean_gross": float(E.sum(axis=1).mean()), "share_gross_gt1": float((E.sum(axis=1) > 1).mean())}
            return x, info
        raise KeyError(scheme)

    # ----------------------------------------------------------------------------------- benchmarks
    def benchmarks(self, set_: str, x_ref: np.ndarray) -> dict:
        b = self.b
        sl = span(b.us_dates, WINDOWS[set_])
        cash, dates = b.us_cash[sl], b.us_dates[sl]
        X6040 = np.column_stack([b.spy[sl] - cash, b.ief[sl] - cash])
        x6040, _ = CB.mix(X6040, cash, dates, CB.static([0.6, 0.4]))
        m = x_ref.std(ddof=1) / x6040.std(ddof=1)
        x_vm = m * x6040 - max(m - 1.0, 0.0) * CB.SPREAD / ANN
        out = {"60_40": describe(x6040, cash, dates), "SPY": describe(b.spy[sl] - cash, cash, dates),
               "60_40_vol_matched": {**describe(x_vm, cash, dates), "scale": float(m)}}
        if set_ != "SE":
            out["BTC"] = describe(SL.to_us(b.btc, b.us_dates)[sl], cash, dates)
        d, lo, hi = EV.paired_ci(x_ref, x6040, ANN, BLOCK, reps=REPS, seed=SEED)
        out["diff_vs_60_40"] = {"diff": d, "lo": lo, "hi": hi}
        return out

    def stress_mask(self, set_: str) -> np.ndarray:
        b = self.b
        sl = span(b.us_dates, WINDOWS[set_])
        m = b.spy[sl] < -0.02
        if set_ != "SE":
            m = m | (SL.to_us(b.btc, b.us_dates)[sl] < -0.05)
        return m


# --------------------------------------------------------------------------------------------- full run
def evaluate(b: Bundle, reps: int = REPS, n_random: int = N_RANDOM_W, n_future: int = N_FUTURE) -> dict:
    global REPS
    REPS = reps
    ev = Evaluator(b)
    rng = np.random.default_rng(SEED)
    configs, series = {}, {}
    for e in plan():
        X, cash, dates, sl = ev.matrix(e["set"])
        x, info = ev.combo(e["scheme"], X, cash, dates, sl)
        series[e["id"]] = x
        configs[e["id"]] = {**describe(x, cash, dates, ci=e["primary"] is not None), **info, "primary": e["primary"]}
    sr = np.array([EV.sharpe_ann(x, 1.0) for x in series.values()])
    var = float(sr.var(ddof=1))
    for k, x in series.items():
        configs[k]["dsr_N15"] = float(deflated_sharpe(x, len(series), var))
        configs[k]["dsr_N49"] = float(deflated_sharpe(x, len(series) + CUM_N_PRIOR, var))

    out = {"configs": configs, "streams": {}, "primary": {}}
    for s in SETS:
        X, cash, dates, sl = ev.matrix(s)
        out["streams"][s] = {n: describe(X[:, i], cash, dates) for i, n in enumerate(SETS[s])}
        out["streams"][s]["correlation"] = corr_block(X, ev.stress_mask(s))

    for p, (s, scheme) in PRIMARY.items():
        names = SETS[s]
        X, cash, dates, sl = ev.matrix(s)
        x = series[f"{s}/{scheme}"]
        st = out["streams"][s]
        best = max(names, key=lambda n: st[n]["sharpe"])
        d_best = EV.paired_ci(x, X[:, names.index(best)], ANN, BLOCK, reps=REPS, seed=SEED)
        # R1 costs x2
        Xc, _, _, _ = ev.matrix(s, swap={n: "cost2x" for n in names})
        xc, _ = ev.combo(scheme, Xc, cash, dates, sl, cost_bps=2 * CB.COST_BPS)
        # R2 leave one out
        loo = {}
        for i, n in enumerate(names):
            rest = [m for m in names if m != n]
            Xr = X[:, [names.index(m) for m in rest]]
            xr = Xr[:, 0] if len(rest) == 1 else ev.combo(scheme, Xr, cash, dates, sl, names=rest)[0]
            loo[n] = sharpe(xr)
        # R3 random static weights
        Wr = rng.dirichlet(np.ones(len(names)), size=n_random)
        rnd = np.array([sharpe(CB.mix(X, cash, dates, CB.static(w))[0]) for w in Wr])
        # R4 stream parameter swaps
        swaps = {}
        variants = {"TF_E": SL.TF_E_VARIANTS, "MR_E": SL.MR_E_VARIANTS, "TF_C": SL.TF_C_VARIANTS,
                    "EV_C": SL.EV_C_VARIANTS}
        for n in names:
            for v in variants[n]:
                Xv, _, _, _ = ev.matrix(s, swap={n: v})
                xv, _ = ev.combo(scheme, Xv, cash, dates, sl)
                swaps[f"{n}/{v}"] = {"sharpe": sharpe(xv), "stream_sharpe": sharpe(Xv[:, names.index(n)]),
                                     "maxdd": maxdd(xv, cash)}
        # R5 haircut 50 %
        Xh = X - 0.5 * X.mean(axis=0)
        xh, _ = ev.combo(scheme, Xh, cash, dates, sl)
        _, hlo, hhi = EV.ci_sharpe(xh, ANN, BLOCK, 0.0, reps=REPS, seed=SEED)
        # R6 crises
        crises = {}
        for c, per in CRISES.items():
            cs = span(dates, per)
            if cs.stop - cs.start < 5:
                continue
            crises[c] = {"combo": float(np.prod(1 + x[cs]) - 1),
                         **{n: float(np.prod(1 + X[cs, i]) - 1) for i, n in enumerate(names)}}
        # R8 future paths
        fut_ret, fut_dd = [], []
        for idx in EV.boot_indices(len(x), BLOCK, n_future, rng):
            idx = idx[:, :ANN]
            path = x[idx]
            fut_ret.append(np.prod(1 + path, axis=1) - 1)
            eq = np.cumprod(1 + path, axis=1)
            fut_dd.append(1 - (eq / np.maximum.accumulate(eq, axis=1)).min(axis=1))
        fut_ret, fut_dd = np.concatenate(fut_ret), np.concatenate(fut_dd)
        corr = st["correlation"]
        stream_dd = {n: st[n]["maxdd"] for n in names}
        least_vol = min(names, key=lambda n: st[n]["vol"])
        sw = np.array([v["sharpe"] for v in swaps.values()])
        cfg = configs[f"{s}/{scheme}"]
        yrs = np.array(list(cfg["yearly_excess"].values()))
        crit = {
            "1_sharpe_ci": {"value": [cfg["sharpe"], cfg["sharpe_lo"], cfg["sharpe_hi"]], "pass": cfg["sharpe_lo"] > 0},
            "2_diversification": {"sharpe": cfg["sharpe"], "best_stream": best, "best_sharpe": st[best]["sharpe"],
                                  "maxdd": cfg["maxdd"], "stream_maxdd": stream_dd, "least_vol": least_vol,
                                  "pass": cfg["sharpe"] > st[best]["sharpe"]
                                  and all(cfg["maxdd"] < stream_dd[n] for n in names if n != least_vol)},
            "3_stability": {"thirds": cfg["thirds"], "share_years_pos": float((yrs > 0).mean()),
                            "pass": min(cfg["thirds"]) > 0 and (yrs > 0).mean() >= 0.7},
            "4_cost2x": {"sharpe": sharpe(xc), "pass": sharpe(xc) > 0},
            "5_leave_one_out": {"sharpe": loo, "pass": min(loo.values()) > 0},
            "6_random_weights": {"p5": float(np.percentile(rnd, 5)), "median": float(np.median(rnd)),
                                 "share_below_primary": float((rnd < cfg["sharpe"]).mean()),
                                 "pass": float(np.percentile(rnd, 5)) > 0},
            "7_stream_params": {"min": float(sw.min()), "median": float(np.median(sw)),
                                "pass": sw.min() > 0 and np.median(sw) >= 0.75 * cfg["sharpe"]},
            "8_correlation": {"mean": corr["mean"], "stress_mean": corr["stress_mean"],
                              "pass": corr["mean"] < 0.3 and corr["stress_mean"] < 0.5},
        }
        out["primary"][p] = {
            "id": f"{s}/{scheme}", "criteria": crit, "n_pass": sum(v["pass"] for v in crit.values()),
            "verdict": "pass" if all(v["pass"] for v in crit.values()) else "fail",
            "diff_vs_best_stream": dict(zip(("diff", "lo", "hi"), d_best)),
            "swaps": swaps, "haircut50": {"sharpe": sharpe(xh), "lo": hlo, "hi": hhi}, "crises": crises,
            "future_1y": {"p_neg": float((fut_ret < 0).mean()), "p_dd_gt_10": float((fut_dd > 0.10).mean()),
                          "p_dd_gt_5": float((fut_dd > 0.05).mean()), "ret_p5": float(np.percentile(fut_ret, 5)),
                          "ret_median": float(np.median(fut_ret))},
            "benchmarks": ev.benchmarks(s, x), "random_weights_sharpes": np.percentile(rnd, [5, 25, 50, 75, 95]),
        }
    out["sr_variance_per_period"] = var
    return out


# --------------------------------------------------------------------------------------------- synthetic
def synthetic(seed: int = 26) -> Bundle:
    """Random streams with small positive drift on a business-day calendar (smoke only)."""
    rng = np.random.default_rng(seed)
    us = np.arange(np.datetime64("2005-01-03"), np.datetime64("2026-09-26"))
    us = us[np.is_busday(us)]
    cd = np.arange(np.datetime64("2018-06-01"), np.datetime64("2026-09-01"))
    n = len(us)
    cash = np.full(n, 0.02 / 252)
    spy = rng.normal(0.0004, 0.012, n)
    ief = rng.normal(0.0002, 0.004, n)
    btc = SL.Stream("BTC", cd, rng.normal(0.001, 0.035, len(cd)))
    base = {"TF_E": (us, 0.00012, 0.003), "MR_E": (us, 0.0001, 0.004), "TF_C": (cd, 0.0002, 0.006),
            "EV_C": (cd[cd >= np.datetime64("2020-05-01")], 0.0002, 0.004)}

    def stream(name, variant="base"):
        d, mu, sd = base[name]
        r = np.random.default_rng(zlib.crc32(f"{name}/{variant}".encode())).normal(mu, sd, len(d))
        expo = np.clip(np.random.default_rng(1).random(len(d)), 0, 1) if name in ("TF_E", "MR_E") else None
        return SL.Stream(name, d, r, expo)

    above = rng.random(n) > 0.3
    return Bundle(us, cash, spy, ief, btc, stream, above)
