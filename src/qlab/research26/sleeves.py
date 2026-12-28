"""The four return streams of research 26 (prereg §3), unchanged rules from research 17 and 19.

Every stream is returned as daily EXCESS returns over the T-bill on its own calendar (`Stream`), and `to_us`
compounds a stream onto US trading days. Research 26 declares the whole history seen (like research 19), so the
loaders bypass every vault on purpose; nothing here selects among strategies.
"""

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from qlab.research15.setup import _load, epoch_15m
from qlab.research16 import engine as G
from qlab.research17 import variants as V
from qlab.research17.setup import START as LEAD_START, day0, n_days
from qlab.research18 import rules as H
from qlab.research19 import combine as C19, crypto_trend as CT, etf_trend as ET, pipeline as PL, rsi2 as R2
from qlab.research19 import setup as S19

BINANCE = S19.BINANCE
NAMES = ("TF_E", "MR_E", "TF_C", "EV_C")


@dataclass
class Stream:
    name: str
    dates: np.ndarray          # datetime64[D], own calendar
    excess: np.ndarray         # daily return minus the T-bill of that day
    exposure: np.ndarray | None = None


# --------------------------------------------------------------------------------------------- variants (§6 R4)
TF_E_VARIANTS = {"band_none": replace(ET.Config(), band=None), "vol15": replace(ET.Config(), vol_target=0.15),
                 "etf9": replace(ET.Config(), tickers=tuple(S19.ETF_TREND_9))}
MR_E_VARIANTS = {"open_fills": replace(R2.Config(), entry_delay=1, exit_at_close=False),
                 "exit_rsi70": replace(R2.Config(), exit_rule="rsi70"),
                 "index4": replace(R2.Config(), tickers=tuple(S19.RSI_INDEX_4)),
                 "pos2": replace(R2.Config(), max_positions=2)}
TF_C_BASE = replace(CT.Config(), tbill_cash=True)
TF_C_VARIANTS = {"btc_only": replace(TF_C_BASE, btc_only=True), "top10": replace(TF_C_BASE, universe_n=10),
                 "delay1": replace(TF_C_BASE, delay=1), "band_none": replace(TF_C_BASE, band=None)}
EV_BASE = V.SPECS[0]                                   # V01_base = research 17 LEAD_K3_LONG
assert EV_BASE.name == "V01_base" and EV_BASE.K == 3.0 and EV_BASE.ratio == 0.5 and EV_BASE.hold == 16
EV_C_VARIANTS = {"K3.5": (replace(EV_BASE, K=3.5), False), "lag0": (replace(EV_BASE, ratio=0.0), False),
                 "hold6h": (replace(EV_BASE, hold=24), False), "delay1": (replace(EV_BASE, delay=1), False),
                 "btc200": (EV_BASE, True)}


def plan_sleeves() -> list[dict]:
    """Every stream configuration that is computed (registered before computing, not counted in N)."""
    out = [{"stream": s, "variant": "base"} for s in NAMES]
    for s, vs in (("TF_E", TF_E_VARIANTS), ("MR_E", MR_E_VARIANTS), ("TF_C", TF_C_VARIANTS), ("EV_C", EV_C_VARIANTS)):
        out += [{"stream": s, "variant": k} for k in vs]
    out += [{"stream": s, "variant": "cost2x"} for s in NAMES]
    return out


# ----------------------------------------------------------------------------------------------- builders
class Builder:
    """Builds streams from the research 19 panels and the research 17 15m panel (loaded once)."""

    def __init__(self):
        self.ctx = PL.Ctx(PL.load_real())
        self._lead = None

    # ETF / crypto daily panels -----------------------------------------------------------------
    @property
    def us_dates(self) -> np.ndarray:
        return self.ctx.d.pe.dates.astype("datetime64[D]")

    @property
    def us_cash(self) -> np.ndarray:
        return np.asarray(self.ctx.d.cash_e, float)

    def tf_e(self, cfg: ET.Config = ET.Config()) -> Stream:
        c, he = self.ctx, self.ctx.he
        res = c.etf(cfg)
        return Stream("TF_E", self.us_dates[he], res.returns[he] - self.us_cash[he], np.asarray(res.exposure[he]))

    def mr_e(self, cfg: R2.Config = R2.Config()) -> Stream:
        out, start = self.ctx.rsi(cfg)
        return Stream("MR_E", self.us_dates[start:], np.asarray(out.returns) - self.us_cash[start:],
                      np.asarray(out.exposure))

    def tf_c(self, cfg: CT.Config = TF_C_BASE) -> Stream:
        c = self.ctx
        res = c.crypto(cfg)
        hc = c.hc
        r = np.asarray(res.returns)[hc]
        tb = np.asarray(c.d.tbill_c)[hc] if cfg.tbill_cash else 0.0
        return Stream("TF_C", c.d.pc.dates.astype("datetime64[D]")[hc], r - tb, np.asarray(res.exposure)[hc])

    def btc_hold(self) -> Stream:
        """Benchmark: BTC spot total return minus T-bill on the crypto calendar, H1a period."""
        c = self.ctx
        hc = c.hc
        r = PL.tr_ret(c.d.pc, c.btc)[hc]
        return Stream("BTC", c.d.pc.dates.astype("datetime64[D]")[hc], np.nan_to_num(r) - np.asarray(c.d.tbill_c)[hc])

    def crypto_tbill(self) -> tuple[np.ndarray, np.ndarray]:
        c = self.ctx
        return c.d.pc.dates.astype("datetime64[D]"), np.asarray(c.d.tbill_c, float)

    # 15m LEAD -----------------------------------------------------------------------------------
    def _lead_data(self):
        if self._lead is None:
            manifest = json.loads((Path("data/raw") / BINANCE / "r15_manifest.json").read_text())
            members = {m: v for m, v in manifest["members"].items()
                       if m >= f"{LEAD_START.year}-{LEAD_START.month:02d}"}
            symbols = sorted({s for vals in members.values() for s in vals})
            btc = V.leader_moves(_load(BINANCE, "spot", "BTCUSDT", None))
            assets = {s: G.Asset.build(_load(BINANCE, "perp", s, None)) for s in symbols}
            self._lead = (members, btc, assets, int(epoch_15m(LEAD_START)), H.ma_gate(btc.c))
        return self._lead

    def ev_c(self, spec: V.Spec = EV_BASE, gated: bool = False) -> Stream:
        members, btc, assets, s0, gate = self._lead_data()
        out = H.run(spec, assets, btc, members, s0, gate if gated else None)
        dates = ((day0() + np.arange(n_days())) * 86400).astype("datetime64[s]").astype("datetime64[D]")
        return Stream("EV_C", dates, np.asarray(out["daily"], float))

    # dispatch -----------------------------------------------------------------------------------
    def stream(self, name: str, variant: str = "base") -> Stream:
        if name == "TF_E":
            cfg = ET.Config() if variant == "base" else (replace(ET.Config(), cost_mult=2.0) if variant == "cost2x"
                                                        else TF_E_VARIANTS[variant])
            return self.tf_e(cfg)
        if name == "MR_E":
            cfg = R2.Config() if variant == "base" else (replace(R2.Config(), cost_mult=2.0) if variant == "cost2x"
                                                        else MR_E_VARIANTS[variant])
            return self.mr_e(cfg)
        if name == "TF_C":
            cfg = TF_C_BASE if variant == "base" else (replace(TF_C_BASE, cost_mult=2.0) if variant == "cost2x"
                                                       else TF_C_VARIANTS[variant])
            return self.tf_c(cfg)
        if name == "EV_C":
            if variant == "base":
                return self.ev_c()
            if variant == "cost2x":
                return self.ev_c(replace(EV_BASE, cost=2 * EV_BASE.cost))
            spec, gated = EV_C_VARIANTS[variant]
            return self.ev_c(spec, gated)
        raise KeyError(name)


# ---------------------------------------------------------------------------------------- calendar alignment
def to_us(s: Stream, us_dates: np.ndarray) -> np.ndarray:
    """Excess returns compounded onto US trading days (`research19.combine.align_to_calendar`): the US day d gets
    the stream's days in (d_prev, d]. Days before the stream starts are 0 (cash). A US-calendar stream that
    already matches is returned as is."""
    ud = np.asarray(us_dates, "datetime64[D]")
    out = np.zeros(len(ud))
    if s.dates.size == 0:
        return out
    a = np.searchsorted(ud, s.dates[0])
    b = np.searchsorted(ud, s.dates[-1], side="right")
    if b <= a:
        return out
    seg = ud[a:b]
    if len(seg) == len(s.dates) and np.array_equal(seg, s.dates):
        out[a:b] = s.excess
        return out
    out[a:b] = C19.align_to_calendar(s.dates, s.excess, seg)
    return out


def exposure_to_us(s: Stream, us_dates: np.ndarray) -> np.ndarray:
    """Exposure on US days (only for US-calendar streams; used by STACK)."""
    ud = np.asarray(us_dates, "datetime64[D]")
    out = np.zeros(len(ud))
    idx = np.searchsorted(ud, s.dates)
    ok = (idx < len(ud)) & (ud[np.minimum(idx, len(ud) - 1)] == s.dates)
    out[idx[ok]] = np.asarray(s.exposure)[ok]
    return out
