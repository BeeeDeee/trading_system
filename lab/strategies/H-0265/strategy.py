"""H-0265: tax-withholding nowcast of the jobs report.

On the session t that is 5 XNYS sessions before an Employment Situation release
(next_empsit_sessions == 5), compute the year-over-year acceleration of withheld
income/FICA tax deposits from the Daily Treasury Statement and hold
-sign(accel)/3 in each of IEI, IEF, TLT from the open of t+1 to the open of t+6.
BIL, SHV, SHY are peers for the event study only (must be priced on t), never traded.
"""
import numpy as np

PARAMS = {"recent_days": 28, "base_days": 84}

YEAR_LAG = 364          # calendar days, 52 weeks (same weekdays)
LEAD = 5                # event: release is LEAD sessions after t
HOLD_ROWS = 5           # decision rows t .. t+4 hold, row t+5 exits (open of t+6)
BONDS = ("IEI", "IEF", "TLT")
PEERS = ("BIL", "SHV", "SHY")
DTS = "dts_withheld_taxes_1d"
CAL = "macro_release_calendar_1d"


def withholding_accel(data, params):
    """(T,) accel per session, NaN where undefined. Uses rows <= t only."""
    R = int(params["recent_days"])
    B = int(params["base_days"])
    rd = np.asarray(data.series[DTS + ".record_date"], dtype=float)
    cum = np.asarray(data.series[DTS + ".withheld_cum"], dtype=float)
    T = rd.shape[0]
    ok = np.isfinite(rd) & np.isfinite(cum)

    # Record rows: the first finite row and every row whose record_date is later
    # than all earlier ones (the series is carried forward between new records).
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
    rd_ev = rd[ev_rows]          # strictly increasing
    cum_ev = cum[ev_rows]

    # number of record rows known by session t, and e = latest record date on t
    k = np.searchsorted(ev_rows, np.arange(T), side="right")
    known = k > 0
    kk = np.maximum(k - 1, 0)
    e = rd_ev[kk]

    def C(x):
        # withheld_cum of the latest record with record_date <= x (known by t,
        # since x <= e and record dates increase with their stamp)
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
        recent = np.log(s_rec) - np.log(s_rec_ly)
        base = np.log(s_base) - np.log(s_base_ly)
        a = recent - base
    accel[good] = a[good]
    return accel


def event_sides(data, params):
    """(T,) side for the bond ETFs on event rows, 0 elsewhere."""
    accel = withholding_accel(data, params)
    nes = np.asarray(data.series[CAL + ".next_empsit_sessions"], dtype=float)
    peers_priced = np.ones(nes.shape[0], dtype=bool)
    for p in PEERS:
        peers_priced &= np.isfinite(data.close[:, data.col(p)])
    is_event = (nes == LEAD) & np.isfinite(accel) & (accel != 0) & peers_priced
    side = np.zeros(nes.shape[0])
    side[is_event] = -np.sign(accel[is_event])
    return side


def target_weights(data, params):
    T = len(data.dates)
    N = len(data.instruments)
    side = event_sides(data, params)
    bcols = np.array([data.col(b) for b in BONDS])
    for p in PEERS:
        data.col(p)
    w = np.zeros((T, N))
    for t in np.flatnonzero(side != 0):
        lst = np.asarray(data.listed[t, bcols], dtype=bool)
        n = int(lst.sum())
        if n == 0:
            continue
        row = np.zeros(N)
        row[bcols[lst]] = side[t] / n
        end = min(t + HOLD_ROWS, T)      # rows t .. t+4 hold; row t+5 back to 0
        w[t:end] = row
        if t + HOLD_ROWS < T:
            w[t + HOLD_ROWS] = 0.0
    return w
