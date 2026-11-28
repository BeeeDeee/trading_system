"""H-0211: US 2-year yield shocks on CPI / payrolls / FOMC days -> EM vs DM country ETFs, dollar-neutral.

Timing (all rows on the ETF / XNYS calendar):
- data.series["fred_macro.DGS2"] is aligned by its clock (next_morning): row r holds the last DGS2 value
  known after the close of r, i.e. DGS2 of session r-1. So at the decision row d = t+1 the value at row d
  is DGS2_t, and the value at the last earlier valid row is the previous DGS2 observation.
- data.series["macro_release_calendar_1d.next_release_sessions"] has clock us_close: row r is session r.
  Session t is a release day when next_release_sessions[t-1] == 1; at decision row d = t+1 that is row d-2.
- Event at decision row d: release day t = d-1, |z_t| >= z_threshold, z_t = dy_t / sigma_t, side = -sign(dy_t).
- Target weights from row d (fill at the open of d+1) through row d+hold_days-1; row d+hold_days is 0
  (exit at the open hold_days sessions after entry). A new event replaces the open position.
"""
import numpy as np

PARAMS = {"hold_days": 5, "z_threshold": 1.0}

EM = ("EWZ", "EWW", "EWT", "EWY", "EZA", "EWM", "FXI", "ECH", "TUR", "THD", "EIDO", "INDA")
DM = ("EWJ", "EWG", "EWU", "EWC", "EWA", "EWL", "EWQ", "EWI", "EWP", "EWN", "EWD", "EWH", "EWS")

DGS2_KEY = "fred_macro.DGS2"
CAL_KEY = "macro_release_calendar_1d.next_release_sessions"

VOL_WINDOW = 252      # sessions t-252..t-1 of daily DGS2 changes
MIN_CHANGES = 200     # at least 200 valid changes in the window
MIN_HISTORY = 252     # sessions of history for an ETF to be eligible
MIN_LEG = 3           # at least 3 EM and 3 DM ETFs eligible


def _shock_z(x):
    """z at each row r for the DGS2 observation held at row r (point-in-time, rows <= r only).

    dy[r] = x[r] - x[last earlier valid row]; NaN where x[r] is missing (no shock that session).
    sigma[r] = std (ddof=1) of valid dy over rows r-252..r-1, NaN if fewer than 200 valid changes.
    """
    x = np.asarray(x, dtype=np.float64)
    T = x.shape[0]
    valid = np.isfinite(x)
    idx = np.where(valid, np.arange(T), -1)
    last = np.maximum.accumulate(idx) if T else idx
    prev = np.full(T, -1, dtype=np.int64)
    if T > 1:
        prev[1:] = last[:-1]
    dy = np.full(T, np.nan)
    ok = valid & (prev >= 0)
    dy[ok] = x[ok] - x[prev[ok]]

    sigma = np.full(T, np.nan)
    if T > VOL_WINDOW:
        # window of the VOL_WINDOW rows strictly before r: rows r-252..r-1, for r >= 252
        win = np.lib.stride_tricks.sliding_window_view(dy[:-1], VOL_WINDOW)   # win[k] = dy[k..k+251]
        fin = np.isfinite(win)
        cnt = np.sum(fin, axis=1)
        v = np.where(fin, win, 0.0)
        safe = np.maximum(cnt, 2)
        m = np.sum(v, axis=1) / safe
        var = np.sum(np.where(fin, (win - m[:, None]) ** 2, 0.0), axis=1) / (safe - 1)
        sigma[VOL_WINDOW:] = np.where(cnt >= MIN_CHANGES, np.sqrt(var), np.nan)   # row r uses rows r-252..r-1
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(np.isfinite(sigma) & (sigma > 0), dy / sigma, np.nan)
    return dy, z


def _events(data, params):
    """Event rows d, side s at d, and eligibility (T, N) of each ETF at d."""
    thr = float(params["z_threshold"])
    x = np.asarray(data.series[DGS2_KEY], dtype=np.float64)
    nrs = np.asarray(data.series[CAL_KEY], dtype=np.float64)
    T = len(data.dates)
    N = len(data.instruments)

    dy, z = _shock_z(x)

    # release day t <=> nrs[t-1] == 1 ; decision row d = t+1 <=> nrs[d-2] == 1
    rel_at_decision = np.zeros(T, dtype=bool)
    if T > 2:
        rel_at_decision[2:] = nrs[:-2] == 1

    with np.errstate(invalid="ignore"):
        big = np.isfinite(z) & (np.abs(z) >= thr)
    ev = rel_at_decision & big
    side = np.where(ev, -np.sign(dy), 0.0)
    ev = ev & (side != 0)

    listed = np.asarray(data.listed, dtype=bool)
    tradable = np.asarray(data.tradable, dtype=bool)
    hist = np.cumsum(listed, axis=0)                     # listed sessions in rows 0..d
    elig = listed & tradable & (hist >= MIN_HISTORY)
    if data.universe is not None:
        elig = elig & np.asarray(data.universe, dtype=bool)
    return ev, side, elig


def target_weights(data, params):
    hold = int(params["hold_days"])
    T = len(data.dates)
    N = len(data.instruments)
    em_cols = np.array([data.col(n) for n in EM], dtype=np.int64)
    dm_cols = np.array([data.col(n) for n in DM], dtype=np.int64)

    ev, side, elig = _events(data, params)
    listed = np.asarray(data.listed, dtype=bool)

    w = np.zeros((T, N), dtype=np.float64)
    book = None
    end = -1                                  # first row at which the open position is exited (weight 0)
    for d in range(T):
        if ev[d]:
            e_em = em_cols[elig[d, em_cols]]
            e_dm = dm_cols[elig[d, dm_cols]]
            if len(e_em) >= MIN_LEG and len(e_dm) >= MIN_LEG:
                s = side[d]
                book = np.zeros(N, dtype=np.float64)
                book[e_em] = s * 0.5 / len(e_em)
                book[e_dm] = -s * 0.5 / len(e_dm)
                end = d + hold
        if book is not None and d < end:
            w[d] = book
        elif book is not None and d >= end:
            book = None
    # an ETF that is no longer listed holds nothing (the engine pays out delistings; weight goes to cash)
    w = np.where(listed, w, 0.0)
    return w
