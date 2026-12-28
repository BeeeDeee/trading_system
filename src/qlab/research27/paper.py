"""Research 27 part B: paper (forward) test of P3 = TF_E + MR_E + TF_C, equal weights (docs/research27/PAPER.md).

Data: ETF days from the research 20 snapshots (`research20.forward.build_panel`), crypto spot days from monthly
data.binance.vision archives rebuilt into a research 9 panel (`crypto_panel`). Everything is recomputed from the
whole history on every run (stateless); a stream started at day t0 holds no position before t0.
"""

import io
import json
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from qlab.data.panel import Panel
from qlab.research8 import download as DL
from qlab.research8.panel import tbill_daily
from qlab.research9 import panel as P9
from qlab.research9.data import tradable_spot
from qlab.research9.setup import PANEL_START
from qlab.research19 import crypto_trend as CT, etf_trend as ET, rsi2 as R2
from qlab.research19 import setup as S19
from qlab.research20 import evaluate as E20
from qlab.research20 import forward as F20
from qlab.research26 import combine as CB, evaluate as E26
from qlab.research26.sleeves import TF_C_BASE, Stream, to_us

T0 = date(2026, 12, 29)                 # first US trading day after the commit of PAPER.md v1.0 (§6)
RAW = Path("data/raw/binance_spot27")
RESULTS = Path("docs/research27/results")
LOCK = Path("docs/research27/paper_lock.json")
REGISTRY = Path("runs/registry/research27.sqlite")
NAMES = ("TF_E", "MR_E", "TF_C")
LOOKS_MONTHS = (12, 24, 36)
ALPHA_LOOK = 0.05 / len(LOOKS_MONTHS)
MIN_DAYS = 240
BAR_COST_MULT = 1.5
ARCHIVE_LAG_DAYS = 7                    # a monthly archive counts as complete 7 days after the month end
ANN = 252


# ------------------------------------------------------------------------------------------------- crypto data
def last_complete_month(today: date) -> str:
    """Latest month M (YYYY-MM) whose end is at least ARCHIVE_LAG_DAYS before `today`."""
    m = today.replace(day=1) - timedelta(days=1)          # end of the previous month
    while m > today - timedelta(days=ARCHIVE_LAG_DAYS):
        m = m.replace(day=1) - timedelta(days=1)
    return f"{m.year}-{m.month:02d}"


def month_end(m: str) -> date:
    y, mo = map(int, m.split("-"))
    return date(y + (mo == 12), mo % 12 + 1, 1) - timedelta(days=1)


def fetch(last_month: str, raw: Path = RAW, workers: int = 24) -> dict:
    """Monthly spot 1d archives of every USDT pair (S3 listing, delisted included) up to `last_month`."""
    syms = tradable_spot(set(DL.list_symbols("spot_1d")))
    res = DL.fetch_many("spot_1d", syms, raw, last_month, workers)
    man = {"last_month": last_month, "created_at": datetime.now(timezone.utc).isoformat(), "symbols": syms,
           "files": sum(r.get("files", 0) for r in res), "new": sum(r.get("new", 0) for r in res),
           "errors": [r for r in res if "error" in r]}
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "manifest.json").write_text(json.dumps(man, indent=1))
    return man


def crypto_panel(end: date, raw: Path = RAW, symbols: list[str] | None = None) -> tuple[Panel, dict, list[str]]:
    """research9.panel.build from PANEL_START to `end`, columns filtered like scripts/r9_build_panel.py."""
    man = json.loads((raw / "manifest.json").read_text())
    if man["errors"]:
        raise SystemExit(f"download errors in {raw}/manifest.json: {len(man['errors'])}")
    syms = symbols or man["symbols"]
    p, extra, syms = P9.build(raw, syms, PANEL_START, end)
    idx = np.flatnonzero(p.listed.any(axis=0))
    p = Panel(p.dates, np.arange(len(idx), dtype=np.int64), *(getattr(p, f)[:, idx] for f in
              ("ret_co", "ret_oc", "tradable", "listed", "delisting", "close_u", "dollar_volume")))
    return p, {k: v[:, idx] for k, v in extra.items()}, [syms[i] for i in idx]


def fred_frame():
    """FRED DTB3 from the research 19 crypto snapshot plus every research 20 snapshot (later files win)."""
    import polars as pl
    files = [Path("data/raw") / S19.BINANCE / "fred_DTB3.csv"] + sorted(F20.S.RAW.glob("*/fred_DTB3.csv"))
    rate = {}
    for f in files:
        df = pl.read_csv(io.BytesIO(f.read_bytes()), infer_schema_length=0)
        for d, v in zip(df[df.columns[0]].to_list(), df[df.columns[1]].to_list()):
            if v not in (None, "", "."):
                rate[d] = v
    ks = sorted(rate)
    return pl.DataFrame({"observation_date": ks, "DTB3": [rate[k] for k in ks]})


# ------------------------------------------------------------------------------------------------- inputs
@dataclass
class Inputs:
    pe: Panel                 # ETF panel incl. forward days
    cash_e: np.ndarray        # T-bill per US day
    tick: list[str]
    pc: Panel                 # crypto panel
    qv: np.ndarray
    syms: list[str]
    tbill_c: np.ndarray       # T-bill per crypto day

    @property
    def us_dates(self) -> np.ndarray:
        return self.pe.dates.astype("datetime64[D]")

    @property
    def c_dates(self) -> np.ndarray:
        return self.pc.dates.astype("datetime64[D]")


def load_inputs(crypto_end: date, raw: Path = RAW) -> Inputs:
    pe, cash_e, tick, _ = F20.build_panel()
    pc, ex, syms = crypto_panel(crypto_end, raw)
    return Inputs(pe, np.asarray(cash_e, float), tick, pc, np.asarray(ex["qv"]), syms,
                  tbill_daily(fred_frame(), pc.dates))


def idx(dates: np.ndarray, d: date) -> int:
    i = int(np.searchsorted(dates, np.datetime64(d, "D")))
    if i >= len(dates) or dates[i] != np.datetime64(d, "D"):
        raise ValueError(f"{d} is not a row of the panel")
    return i


# ------------------------------------------------------------------------------------------------- streams
def tf_e(inp: Inputs, start: date, cost_mult: float = 1.0) -> Stream:
    """First decision on the close of the US day before `start`, filled at the open of `start`."""
    t0 = idx(inp.us_dates, start)
    r = ET.run_panel(inp.pe, inp.tick, replace(ET.Config(), cost_mult=cost_mult), t0 - 1, inp.cash_e)
    return Stream("TF_E", inp.us_dates[t0:], np.asarray(r.returns)[t0:] - inp.cash_e[t0:],
                  np.asarray(r.exposure)[t0:])


def mr_e(inp: Inputs, start: date, cost_mult: float = 1.0) -> Stream:
    """First decision on the close of `start`."""
    t0 = idx(inp.us_dates, start)
    o = R2.run_panel(inp.pe, inp.tick, replace(R2.Config(), cost_mult=cost_mult), t0, inp.cash_e)
    return Stream("MR_E", inp.us_dates[t0:], np.asarray(o.returns) - inp.cash_e[t0:], np.asarray(o.exposure))


def tf_c(inp: Inputs, start: date, cost_mult: float = 1.0) -> Stream:
    """First decision on the close (UTC) of the day before `start`, filled at the open of `start`."""
    t0 = idx(inp.c_dates, start)
    cfg = replace(TF_C_BASE, cost_mult=cost_mult)
    r = CT.run_panel(inp.pc, inp.qv, inp.syms, cfg, t0 - 1, inp.tbill_c, cost=P9.cost_rate(inp.qv, cost_mult))
    return Stream("TF_C", inp.c_dates[t0:], np.asarray(r.returns)[t0:] - inp.tbill_c[t0:],
                  np.asarray(r.exposure)[t0:])


def us_end(inp: Inputs) -> int:
    """Exclusive end row on the US calendar: last US day <= the last crypto day (PAPER §5.3)."""
    return int(np.searchsorted(inp.us_dates, inp.c_dates[-1], side="right"))


def matrix(inp: Inputs, streams: list[Stream], first: date, end: int | None = None):
    """(X, cash, dates) on US days [first, end): excess returns of the streams compounded onto US days."""
    a = int(np.searchsorted(inp.us_dates, np.datetime64(first, "D")))
    b = us_end(inp) if end is None else end
    ud = inp.us_dates[:b]
    X = np.column_stack([to_us(s, ud)[a:] for s in streams])
    return X, inp.cash_e[a:b], ud[a:]


def p3(inp: Inputs, start_us: date, start_c: date, first: date, cost_mult: float = 1.0, scheme: str = "EW",
       end: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """P3 excess returns on US days from `first`: (x, X, cash, dates). Streams start at start_us / start_c."""
    S = [tf_e(inp, start_us, cost_mult), mr_e(inp, start_us, cost_mult), tf_c(inp, start_c, cost_mult)]
    X, cash, dates = matrix(inp, S, first, end)
    fn = CB.ew(3) if scheme == "EW" else CB.erc()
    x, _ = CB.mix(X, cash, dates, fn, CB.COST_BPS * cost_mult)
    return x, X, cash, dates


# ------------------------------------------------------------------------------------------------- evaluation
def look_dates(calendar: np.ndarray, t0: date = T0) -> list[date | None]:
    """Last US trading day on or before the day before each anniversary of T0; None while the calendar does not
    reach that day yet (otherwise the last day of incomplete data would pass as the decision day)."""
    cal = np.asarray(calendar, dtype="datetime64[D]")
    out = []
    for m in LOOKS_MONTHS:
        ann = np.datetime64(date(t0.year + m // 12, t0.month, t0.day) - timedelta(days=1), "D")
        ok = cal[cal <= ann]
        out.append(ok[-1].astype(object) if len(ok) and cal[-1] >= ann else None)
    return out


def decide(look: int, h: dict, alpha: float = ALPHA_LOOK) -> str:
    """State at decision `look` (1..3), PAPER §7. h: n_days, sharpe_x1, sharpe_x1.5, up90, p."""
    if h["n_days"] < MIN_DAYS:
        return "malo_dat"
    last = look == len(LOOKS_MONTHS)
    if h["up90"] <= 0 or (last and h["sharpe_x1"] <= 0):
        return "zamitnuto"
    bar = h["sharpe_x1.5"] > 0 and h["sharpe_x1"] > 0
    if bar and h["p"] < alpha:
        return "potvrzeno"
    if last:
        return "nepotvrzeno"
    return "konzistentni_nepotvrzeno" if bar else "neprukazne"


def sharpe(x) -> float:
    return float(np.mean(x) / np.std(x, ddof=1) * np.sqrt(ANN)) if len(x) > 1 and np.std(x) > 0 else float("nan")


def metrics(inp: Inputs, end: int | None = None, t0: date = T0) -> dict:
    """Everything for US days [T0, end): decision inputs (x1, x1.5), reports (x2, ERC, streams, benchmarks)."""
    run = {m: p3(inp, t0, t0, t0, m, end=end) for m in (1.0, BAR_COST_MULT, 2.0)}
    x, X, cash, dates = run[1.0]
    boots = E20.boot_sharpe(x + cash, cash)
    out = {"t0": str(t0), "asof": str(dates[-1]) if len(dates) else None, "n_days": len(x),
           "crypto_last_day": str(inp.c_dates[-1]), "etf_last_day": str(inp.us_dates[-1]),
           "sharpe_x1": sharpe(x), "sharpe_x1.5": sharpe(run[BAR_COST_MULT][0]), "sharpe_x2": sharpe(run[2.0][0]),
           "p": E20.p_value(boots), "up90": E20.upper90(boots), "lo90": float(np.quantile(boots, 0.05))}
    if len(x) < 2:
        return out
    out["P3"] = E26.describe(x, cash, dates)
    out["streams"] = {n: {"sharpe": sharpe(X[:, i]), "maxdd": E26.maxdd(X[:, i], cash),
                          "total_excess": float(np.prod(1 + X[:, i]) - 1)} for i, n in enumerate(NAMES)}
    C = np.corrcoef(X.T)
    out["corr"] = {"matrix": C.tolist(), "mean": float(C[np.triu_indices(3, 1)].mean())}
    out["alarm_drawdown"] = out["P3"]["maxdd"] > 0.0667
    xe, *_ = p3(inp, t0, t0, t0, 1.0, "ERC", end)
    out["P3_ERC_sharpe"] = sharpe(xe)
    a = int(np.searchsorted(inp.us_dates, np.datetime64(t0, "D")))
    b = a + len(x)
    tr = lambda tk: ((1 + np.asarray(inp.pe.ret_co[a:b, inp.tick.index(tk)])) *  # noqa: E731
                     (1 + np.asarray(inp.pe.ret_oc[a:b, inp.tick.index(tk)])) - 1) - cash
    X6 = np.column_stack([tr("SPY"), tr("IEF")])
    x6, _ = CB.mix(X6, cash, dates, CB.static([0.6, 0.4]))
    k = x.std(ddof=1) / x6.std(ddof=1) if x6.std() > 0 else 1.0
    btc = inp.syms.index("BTCUSDT")
    rb = (1 + np.asarray(inp.pc.ret_co[:, btc])) * (1 + np.asarray(inp.pc.ret_oc[:, btc])) - 1 - inp.tbill_c
    c0 = idx(inp.c_dates, t0)
    xb = to_us(Stream("BTC", inp.c_dates[c0:], np.nan_to_num(rb[c0:])), inp.us_dates[:b])[a:]
    out["benchmarks"] = {"SPY": sharpe(X6[:, 0]), "60_40": sharpe(x6),
                         "60_40_vol_matched": sharpe(k * x6 - max(k - 1, 0) * CB.SPREAD / ANN), "BTC": sharpe(xb),
                         "MR_E": out["streams"]["MR_E"]["sharpe"]}
    return out
