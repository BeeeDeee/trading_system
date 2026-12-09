"""H-0261 merger-arbitrage spread in pinned takeover targets (LIQ-500, long-only).

Rules (card signal.description):
  r = (1 + ret_co) * (1 + ret_oc) - 1, the close-to-close total return.
  (1) jump day t: r[t] >= jump_min and member on t; excluded if ea_reaction_day == 1 on any of t-1..t+3
      (NaN flags are skipped).
  (2) at the close of f = t+3: s_pre = std of r over t-63..t-1 (>= 50 valid values), s_post = std of r over
      t+1..t+3; fire if s_post <= 0.33 * s_pre, compounded r over t+1..t+3 within [-2 %, +2 %], and the stock
      is a listed, tradable member on t+3; at most one fire per stock per 252 sessions.
  (3) entry at the open of t+4 (decision row t+3); exit at the next open after the first of: delisting /
      not listed, max_hold_days sessions since entry, |r| >= 10 %, leaving the universe.
  (4) every open position gets min(0.10, 1 / N_open); weights are reset only on rows where a position is
      entered or exited (NaN rows otherwise, positions drift).
"""
import numpy as np

PARAMS = {"jump_min": 0.15, "max_hold_days": 126}

PRE_WINDOW = 63        # sessions t-63..t-1
PRE_MIN_OBS = 50       # valid returns required in the pre window
POST_WINDOW = 3        # sessions t+1..t+3
VOL_RATIO = 0.33       # s_post <= 0.33 * s_pre
POST_BAND = 0.02       # compounded t+1..t+3 return within +-2 %
REFRACTORY = 252       # at most one fire per stock per 252 sessions
BREAK_MOVE = 0.10      # |r| >= 10 % ends the pinned state
MAX_WEIGHT = 0.10      # per-position cap


def _returns(data):
    ret_co = np.asarray(data.ret_co, dtype=np.float64)
    ret_oc = np.asarray(data.ret_oc, dtype=np.float64)
    close = np.asarray(data.close, dtype=np.float64)
    listed = np.asarray(data.listed, dtype=bool)
    r = (1.0 + ret_co) * (1.0 + ret_oc) - 1.0
    valid = listed & np.isfinite(close) & np.isfinite(r)
    r = np.where(valid, r, np.nan)
    return r, valid


def _members(data):
    uni = data.universe
    if uni is None:
        raise ValueError("H-0261 needs the point-in-time LIQ-500 universe (data.universe is None)")
    return np.asarray(uni, dtype=bool)


def pinned_fires(data, params):
    """(T, N) bool: the pinned-target event fires after the close of row f = t+3 (rows <= f only)."""
    jump_min = float(params["jump_min"])
    r, valid = _returns(data)
    uni = _members(data)
    tradable = np.asarray(data.tradable, dtype=bool)
    listed = np.asarray(data.listed, dtype=bool)
    ea = np.asarray(data.extras["ea_reaction_day"], dtype=np.float64)
    T, N = r.shape
    fires = np.zeros((T, N), dtype=bool)
    if T < PRE_WINDOW + POST_WINDOW + 1:
        return fires
    r_filled = np.where(valid, r, -np.inf)
    cand = valid & uni & (r_filled >= jump_min)
    cand[:PRE_WINDOW] = False                 # the pre window t-63..t-1 must exist
    cand[T - POST_WINDOW:] = False            # t+3 must be a row of the view
    ts, js = np.nonzero(cand)
    order = np.lexsort((ts, js))              # by stock, then by date
    last_fire = {}
    for k in order:
        t = int(ts[k])
        j = int(js[k])
        f = t + POST_WINDOW
        prev = last_fire.get(j)
        if prev is not None and f - prev < REFRACTORY:
            continue
        if not (uni[f, j] and tradable[f, j] and listed[f, j]):
            continue
        if not valid[t + 1:f + 1, j].all():
            continue
        if np.any(ea[t - 1:f + 1, j] == 1.0):  # NaN compares False: exclusion skipped
            continue
        pre_ok = valid[t - PRE_WINDOW:t, j]
        if int(pre_ok.sum()) < PRE_MIN_OBS:
            continue
        pre = r[t - PRE_WINDOW:t, j][pre_ok]
        post = r[t + 1:f + 1, j]
        s_pre = float(np.std(pre, ddof=1))
        s_post = float(np.std(post, ddof=1))
        if not s_post <= VOL_RATIO * s_pre:
            continue
        cum = float(np.prod(1.0 + post) - 1.0)
        if not (-POST_BAND <= cum <= POST_BAND):
            continue
        fires[f, j] = True
        last_fire[j] = f
    return fires


def target_weights(data, params):
    hold = int(params["max_hold_days"])
    fires = pinned_fires(data, params)
    r, valid = _returns(data)
    uni = _members(data)
    listed = np.asarray(data.listed, dtype=bool)
    delisting = np.asarray(data.delisting, dtype=bool)
    T, N = fires.shape
    W = np.full((T, N), np.nan)
    fire_rows = {}
    fs, fj = np.nonzero(fires)
    for f, j in zip(fs, fj):
        fire_rows.setdefault(int(f), []).append(int(j))
    open_pos = {}                             # column -> fire (decision) row
    for d in range(T):
        changed = False
        if open_pos:
            for j, f in list(open_pos.items()):
                if (d - f >= hold                       # held max_hold_days sessions (f+1..f+hold)
                        or delisting[d, j] or not listed[d, j]
                        or not uni[d, j]
                        or (valid[d, j] and abs(r[d, j]) >= BREAK_MOVE)):
                    del open_pos[j]
                    changed = True
        new = fire_rows.get(d)
        if new:
            for j in new:
                if j not in open_pos:
                    open_pos[j] = d
                    changed = True
        if changed:
            row = np.zeros(N)
            if open_pos:
                row[list(open_pos.keys())] = min(MAX_WEIGHT, 1.0 / len(open_pos))
            W[d] = row
    return W
