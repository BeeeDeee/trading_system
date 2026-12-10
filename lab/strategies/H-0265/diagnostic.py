"""H-0265 mechanism diagnostic: same event and side as strategy.py (code copied).

Event on session t: next_empsit_sessions == 5, accel defined and != 0, BIL/SHV/SHY
priced on t. IEI, IEF, TLT are marked (where listed and tradable) with side
-sign(accel). BIL, SHV, SHY are never marked.
"""
import numpy as np

YEAR_LAG = 364
LEAD = 5
BONDS = ("IEI", "IEF", "TLT")
PEERS = ("BIL", "SHV", "SHY")
DTS = "dts_withheld_taxes_1d"
CAL = "macro_release_calendar_1d"


def _accel(data, params):
    R = int(params["recent_days"])
    B = int(params["base_days"])
    rd = np.asarray(data.series[DTS + ".record_date"], dtype=float)
    cum = np.asarray(data.series[DTS + ".withheld_cum"], dtype=float)
    T = rd.shape[0]
    ok = np.isfinite(rd) & np.isfinite(cum)
    ev_rows = []
    last = -np.inf
    for t in range(T):
        if ok[t] and rd[t] > last:
            ev_rows.append(t)
            last = rd[t]
    accel = np.full(T, np.nan)
    if not ev_rows:
        return accel
    ev_rows = np.asarray(ev_rows, dtype=np.int64)
    rd_ev = rd[ev_rows]
    cum_ev = cum[ev_rows]
    k = np.searchsorted(ev_rows, np.arange(T), side="right")
    known = k > 0
    kk = np.maximum(k - 1, 0)
    e = rd_ev[kk]

    def C(x):
        idx = np.searchsorted(rd_ev, x, side="right") - 1
        valid = (idx >= 0) & (idx <= kk) & known
        val = cum_ev[np.clip(idx, 0, None)]
        return np.where(valid, val, np.nan)

    def S(x, L):
        return C(x) - C(x - L)

    s_rec = S(e, R)
    s_rec_ly = S(e - YEAR_LAG, R)
    s_base = S(e - R, B)
    s_base_ly = S(e - YEAR_LAG - R, B)
    good = known.copy()
    for s in (s_rec, s_rec_ly, s_base, s_base_ly):
        good &= np.isfinite(s) & (s > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = (np.log(s_rec) - np.log(s_rec_ly)) - (np.log(s_base) - np.log(s_base_ly))
    accel[good] = a[good]
    return accel


def events(data, params):
    T = len(data.dates)
    N = len(data.instruments)
    accel = _accel(data, params)
    nes = np.asarray(data.series[CAL + ".next_empsit_sessions"], dtype=float)
    peers_priced = np.ones(T, dtype=bool)
    for p in PEERS:
        peers_priced &= np.isfinite(data.close[:, data.col(p)])
    is_event = (nes == LEAD) & np.isfinite(accel) & (accel != 0) & peers_priced
    sgn = np.zeros(T)
    sgn[is_event] = -np.sign(accel[is_event])

    mask = np.zeros((T, N), dtype=bool)
    side = np.ones((T, N))
    in_uni = np.ones((T, N), dtype=bool) if data.universe is None else np.asarray(data.universe, dtype=bool)
    for b in BONDS:
        j = data.col(b)
        m = is_event & np.asarray(data.listed[:, j], dtype=bool) & np.asarray(data.tradable[:, j], dtype=bool) & in_uni[:, j]
        mask[:, j] = m
        side[m, j] = sgn[m]
    return mask, side
