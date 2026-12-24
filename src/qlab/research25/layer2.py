"""Layer 2 of research 25 (prereg §7): the event calendar filter EVT and LightGBM meta-labeling ML.

Both act only on new entries; open positions run on. EVT blocks a fill (open t+1) whose New York date is a FOMC
statement, CPI or Employment Situation day, or the NYSE trading day before one. ML scores every signal bar of
the rule and keeps those with p > the share of winning trades in its training set; the model is retrained
every calendar year on the rule's trades that were resolved before the year (purge = T_max bars).
"""

import json
from pathlib import Path

import numpy as np

from qlab.research25 import engine, features
from qlab.research25.data import CRYPTO, ET, HOUR_MS, Book
from qlab.research25.evaluate import Asset, Variant, hold, run_trades

EVENTS = Path("docs/research25/data/events.json")
LGB_PARAMS = dict(n_estimators=200, max_depth=3, learning_rate=0.05, min_child_samples=20, random_state=0,
                  deterministic=True, force_row_wise=True, n_jobs=1, verbose=-1)
MIN_TRAIN = 50                       # fewer resolved trades (or one class only) -> the year takes every signal
FEATURES = ("dsma_m", "dsma_h", "slope_m", "slope_h", "z6", "z24", "rsi14", "atr_rel", "dsup", "risk_atr",
            "hour", "dow", "days_to_event", "htf20")


def load_events(path: Path = EVENTS) -> np.ndarray:
    e = json.loads(path.read_text())["events"]
    return np.unique(np.array([d for k in ("fomc", "cpi", "nfp") for d in e[k]], "datetime64[D]"))


def _et_local_ms(t_ms: np.ndarray) -> np.ndarray:
    """Bar start in New York wall-clock ms (the UTC offset is looked up once per UTC day, at noon)."""
    from datetime import datetime
    day = (t_ms // (24 * HOUR_MS)).astype(np.int64)
    u, inv = np.unique(day, return_inverse=True)
    off = np.array([datetime.fromtimestamp(int(d) * 86400 + 12 * 3600, ET).utcoffset().total_seconds() * 1000
                    for d in u], np.int64)
    return t_ms + off[inv]


def et_date(t_ms: np.ndarray) -> np.ndarray:
    return (_et_local_ms(t_ms) // (24 * HOUR_MS)).astype("datetime64[D]")


def et_hour(t_ms: np.ndarray) -> np.ndarray:
    return (_et_local_ms(t_ms) % (24 * HOUR_MS)) / HOUR_MS


def blocked_days(events: np.ndarray, trading_days: np.ndarray) -> np.ndarray:
    """Event days plus the NYSE trading day before each one."""
    k = np.searchsorted(trading_days, events, side="left")
    prev = trading_days[np.clip(k - 1, 0, len(trading_days) - 1)][k >= 1]
    return np.unique(np.r_[events, prev])


def evt_block(bars: dict[str, np.ndarray], blocked: np.ndarray) -> np.ndarray:
    """Signal bars t whose fill bar t+1 falls on a blocked New York date."""
    d = et_date(bars["t_ms"])
    bad = np.isin(d, blocked)
    return np.r_[bad[1:], False]


# ---------------------------------------------------------------------------------------------- ML features

def _group_at(gid, last, h, l, c, n_period):
    _, _, gc, _, comp = features.groups(gid, last, h, l, c)
    s50, e50 = features.sma(gc, n_period), features.ema(gc, n_period)
    ok = comp >= 1
    sma_t, slope = np.full(len(c), np.nan), np.full(len(c), np.nan)
    sma_t[comp >= 0] = s50[comp[comp >= 0]]
    with np.errstate(invalid="ignore", divide="ignore"):
        slope[ok] = e50[comp[ok]] / e50[comp[ok] - 1] - 1
    return sma_t, slope


def ml_matrix(a: Asset, book: Book, hk: str, events: np.ndarray, stop: np.ndarray | None = None) -> np.ndarray:
    """Feature matrix (n_bars x len(FEATURES)); every column uses data up to the close of bar t only."""
    b, f = a.bars, a.feats
    o, h, l, c = (b[k].astype(float) for k in ("o", "h", "l", "c"))
    n = len(c)
    atr = f.atr
    sma_m, slope_m = _group_at(b["m_id"], b["m_last"], h, l, c, 50)
    sma_h, slope_h = _group_at(b["h_id"], b["h_last"], h, l, c, 50)
    lr = np.r_[0.0, np.log(c[1:] / c[:-1])]
    sd = features.rolling_std(lr, book.sigma_window)
    z = {}
    for k in (6, 24):
        r = np.full(n, np.nan)
        r[k:] = np.log(c[k:] / c[:-k])
        z[k] = r / (sd * np.sqrt(k))
    rsi = features.rsi_wilder(c, 14)
    d_et = et_date(b["t_ms"])
    nxt = np.searchsorted(events, d_et, side="left")
    dte = np.where(nxt < len(events), (events[np.minimum(nxt, len(events) - 1)] - d_et).astype(float), np.nan)
    hour = (b["t_ms"] % (24 * HOUR_MS)) / HOUR_MS if book is CRYPTO else et_hour(b["t_ms"])
    dow = ((d_et.astype(np.int64) + 3) % 7).astype(float)                     # Monday = 0
    on = f.regime[hk] & f.avail
    if "blackout_hold" in b:
        on = on & ~b["blackout_hold"]
    p, _ = engine.regime_pnl(o, c, b["fund"].astype(float), on, a.entry_ok, book.cost)
    w = 20 * (24 if book is CRYPTO else 7)
    cs = np.r_[0.0, np.cumsum(p)]
    htf20 = cs[1:] - cs[np.maximum(np.arange(1, n + 1) - w, 0)]
    with np.errstate(invalid="ignore", divide="ignore"):
        risk = np.maximum((c - stop) / atr, engine.MIN_RISK_ATR) if stop is not None else np.full(n, np.nan)
        cols = {"dsma_m": (c - sma_m) / atr, "dsma_h": (c - sma_h) / atr, "slope_m": slope_m, "slope_h": slope_h,
                "z6": z[6], "z24": z[24], "rsi14": rsi, "atr_rel": atr / c, "dsup": (c - f.support_pivot) / atr,
                "risk_atr": risk, "hour": hour, "dow": dow, "days_to_event": dte, "htf20": htf20}
    return np.column_stack([cols[k] for k in FEATURES])


def ml_masks(assets: list[Asset], book: Book, v: Variant, events: np.ndarray) -> tuple[list[np.ndarray], dict]:
    """Per-asset masks of signal bars the ML filter keeps, the first scored year and per-year model info.

    Training data for year Y: the rule's trades (with the rule's own position blocking) whose signal bar is at
    least T_max bars before the asset's first bar of Y and whose exit is before it. The first calendar year with
    rule trades is training only, so the ML variant is evaluated from the next year on."""
    import lightgbm as lgb

    rule, _ = run_trades(assets, v, book.cost, hold(book, v))
    X, years, sig_t = [], [], []
    for a in assets:
        t, stop = features.signals(a.feats, a.bars, v.h, v.c, v.s, a.entry_ok)
        stop_full = np.full(len(a.bars["c"]), np.nan)
        stop_full[t] = stop
        X.append(ml_matrix(a, book, v.h, events, stop_full))
        years.append(a.bars["date"].astype("datetime64[Y]").astype(int) + 1970)
        sig_t.append(t)
    tr_sig = [tr["entry"] - 1 for tr in rule]
    all_years = np.concatenate([y[s] for y, s in zip(years, tr_sig)])
    if len(all_years) == 0:
        return [np.zeros(len(a.bars["c"]), bool) for a in assets], {"first_year": None, "years": {}}
    y0 = int(all_years.min())
    last = int(max(y.max() for y in years))
    masks = [np.zeros(len(a.bars["c"]), bool) for a in assets]
    info = {"first_year": y0 + 1, "years": {}}
    for Y in range(y0 + 1, last + 1):
        Xs, ys = [], []
        for ai, a in enumerate(assets):
            first = np.searchsorted(years[ai], Y)                              # first bar of year Y
            s, x = tr_sig[ai], rule[ai]["exit"]
            m = (s <= first - 1 - hold(book, v)) & (x < first)
            Xs.append(X[ai][s[m]])
            ys.append(rule[ai]["net"][m] > 0)
        Xtr, ytr = np.concatenate(Xs), np.concatenate(ys)
        base = float(ytr.mean()) if len(ytr) else float("nan")
        model = None
        if len(ytr) >= MIN_TRAIN and 0 < ytr.sum() < len(ytr):
            model = lgb.LGBMClassifier(**LGB_PARAMS).fit(Xtr, ytr)
        kept = scored = 0
        for ai in range(len(assets)):
            t = sig_t[ai]
            t = t[years[ai][t] == Y]
            if len(t) == 0:
                continue
            keep = np.ones(len(t), bool) if model is None else model.predict_proba(X[ai][t])[:, 1] > base
            masks[ai][t[keep]] = True
            kept += int(keep.sum())
            scored += len(t)
        info["years"][Y] = {"train": int(len(ytr)), "base_rate": base, "model": model is not None,
                            "signals": scored, "kept": kept}
    return masks, info


# ---------------------------------------------------------------------------------------------- frozen model

def train_final(assets: list[Asset], book: Book, v: Variant, events: np.ndarray):
    """The holdout model: trained once on every resolved rule trade of the dev stage (exit inside the data)."""
    import lightgbm as lgb

    rule, _ = run_trades(assets, v, book.cost, hold(book, v))
    Xs, ys = [], []
    for a, tr in zip(assets, rule):
        t, stop = features.signals(a.feats, a.bars, v.h, v.c, v.s, a.entry_ok)
        stop_full = np.full(len(a.bars["c"]), np.nan)
        stop_full[t] = stop
        X = ml_matrix(a, book, v.h, events, stop_full)
        m = tr["reason"] != engine.R_END
        Xs.append(X[tr["entry"][m] - 1])
        ys.append(tr["net"][m] > 0)
    X, y = np.concatenate(Xs), np.concatenate(ys)
    return lgb.LGBMClassifier(**LGB_PARAMS).fit(X, y), float(y.mean()), int(len(y))


def masks_from_model(assets: list[Asset], book: Book, v: Variant, events: np.ndarray, booster, base: float):
    """Signal bars kept by a frozen booster (lightgbm.Booster): p > base rate of its training set."""
    out = []
    for a in assets:
        t, stop = features.signals(a.feats, a.bars, v.h, v.c, v.s, a.entry_ok)
        stop_full = np.full(len(a.bars["c"]), np.nan)
        stop_full[t] = stop
        X = ml_matrix(a, book, v.h, events, stop_full)
        m = np.zeros(len(a.bars["c"]), bool)
        if len(t):
            m[t[booster.predict(X[t]) > base]] = True
        out.append(m)
    return out
