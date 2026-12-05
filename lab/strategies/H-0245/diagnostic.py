import numpy as np

# Same event definition as strategy.py (copied: diagnostic.py is a separate file).
SIG_LB = 63
SIG_MIN = 40
EST_LO, EST_HI, EST_MIN = 300, 11, 3
YR_LO, YR_HI = 262, 242
DUP_LO, DUP_HI = 5, 1


def _prefix(x):
    c = np.zeros((x.shape[0] + 1,) + x.shape[1:], dtype=np.float64)
    np.cumsum(x, axis=0, out=c[1:])
    return c


def _window_sum(c, lo, hi):
    T = c.shape[0] - 1
    t = np.arange(T)
    b = np.clip(t - hi + 1, 0, T)
    a = np.clip(t - lo, 0, T)
    a = np.minimum(a, b)
    return c[b] - c[a]


def _reaction_z(ret_co, ret_oc, valid, member):
    r = (1.0 + ret_co.astype(np.float64)) * (1.0 + ret_oc.astype(np.float64)) - 1.0
    ok_r = valid & np.isfinite(r)
    r = np.where(ok_r, r, np.nan)
    in_mkt = ok_r & member
    cnt = in_mkt.sum(axis=1)
    tot = np.where(in_mkt, r, 0.0).sum(axis=1)
    mkt = np.full(r.shape[0], np.nan)
    np.divide(tot, cnt, out=mkt, where=cnt > 0)
    adj = r - mkt[:, None]
    ok = np.isfinite(adj)
    x = np.where(ok, adj, 0.0)
    n = _window_sum(_prefix(ok.astype(np.float64)), SIG_LB, 1)
    s1 = _window_sum(_prefix(x), SIG_LB, 1)
    s2 = _window_sum(_prefix(x * x), SIG_LB, 1)
    enough = n >= SIG_MIN
    nn = np.where(enough, n, 2.0)
    var = (s2 - s1 * s1 / nn) / (nn - 1.0)
    sigma = np.sqrt(np.maximum(var, 0.0))
    good = enough & (sigma > 0) & ok
    z = np.full(r.shape, np.nan)
    np.divide(adj, sigma, out=z, where=good)
    return z


def events(data, params):
    uni = data.universe
    if uni is None:
        raise ValueError("H-0245 needs the LIQ-500 point-in-time universe")
    member = np.asarray(uni, dtype=bool)
    tradable = np.asarray(data.tradable, dtype=bool)
    valid = np.asarray(data.listed, dtype=bool) & np.isfinite(data.close)
    ea = np.asarray(data.extras["ea_reaction_day"], dtype=np.float64)

    E = (ea == 1.0)
    T = E.shape[0]
    cE = _prefix(E.astype(np.float64))
    established = _window_sum(cE, EST_LO, EST_HI) >= EST_MIN
    year_ago = _window_sum(cE, YR_LO, YR_HI)
    recent = _window_sum(cE, DUP_LO, DUP_HI)
    t = np.arange(T)
    firm_hist = cE[np.clip(t - YR_HI + 1, 0, T)] > 0   # year-ago window inside the firm's 2.02 history
    z = _reaction_z(data.ret_co, data.ret_oc, valid, member)
    big = np.isfinite(z) & (np.abs(z) >= float(params["z_threshold"]))
    mask = (E & established & (year_ago == 0) & firm_hist
            & (recent == 0) & member & tradable & big)
    side = np.where(mask, np.sign(np.nan_to_num(z)), 0.0)
    return mask, side
