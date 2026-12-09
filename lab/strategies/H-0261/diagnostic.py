"""H-0261 mechanism test: the pinned-target event, the same rule as the strategy's entries (copied)."""
import numpy as np

PRE_WINDOW = 63
PRE_MIN_OBS = 50
POST_WINDOW = 3
VOL_RATIO = 0.33
POST_BAND = 0.02
REFRACTORY = 252


def events(data, params):
    jump_min = float(params["jump_min"])
    ret_co = np.asarray(data.ret_co, dtype=np.float64)
    ret_oc = np.asarray(data.ret_oc, dtype=np.float64)
    close = np.asarray(data.close, dtype=np.float64)
    listed = np.asarray(data.listed, dtype=bool)
    tradable = np.asarray(data.tradable, dtype=bool)
    if data.universe is None:
        raise ValueError("H-0261 needs the point-in-time LIQ-500 universe (data.universe is None)")
    uni = np.asarray(data.universe, dtype=bool)
    ea = np.asarray(data.extras["ea_reaction_day"], dtype=np.float64)
    r = (1.0 + ret_co) * (1.0 + ret_oc) - 1.0
    valid = listed & np.isfinite(close) & np.isfinite(r)
    r = np.where(valid, r, np.nan)
    T, N = r.shape
    mask = np.zeros((T, N), dtype=bool)
    if T < PRE_WINDOW + POST_WINDOW + 1:
        return mask, None
    r_filled = np.where(valid, r, -np.inf)
    cand = valid & uni & (r_filled >= jump_min)
    cand[:PRE_WINDOW] = False
    cand[T - POST_WINDOW:] = False
    ts, js = np.nonzero(cand)
    order = np.lexsort((ts, js))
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
        if np.any(ea[t - 1:f + 1, j] == 1.0):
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
        mask[f, j] = True
        last_fire[j] = f
    return mask, None
