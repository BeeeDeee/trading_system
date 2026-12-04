"""H-0238: dealer takedown surprise at Treasury coupon auctions -> IG credit ETFs vs Treasury ETFs.

Auction sessions of a tenor are the rows where its (carried-forward) dealer_share differs
from the previous row, plus its first finite row. z-scores use the previous 12 auction
sessions of the same tenor. S(d) = mean z over tenors auctioning on d. S >= k: credit short,
Treasuries long; S <= -k: credit long, Treasuries short; held hold_days sessions, restarted
by any new event.
"""
import numpy as np

PARAMS = {"hold_days": 5, "k": 1.0}

TENORS = ("y05", "y07", "y10", "y30")
DATASET = "treasury_auction_results_1d"
CREDIT = ("LQD", "VCIT")
TREASURY = ("IEF", "IEI", "TLH")
WINDOW = 12


def auction_flags(share):
    """(T,) bool: row is an auction session (value changes vs previous row, or first finite row)."""
    s = np.asarray(share, dtype=float)
    fin = np.isfinite(s)
    flag = np.zeros(s.shape[0], dtype=bool)
    if s.shape[0] == 0:
        return flag
    flag[0] = fin[0]
    prev = s[:-1]
    cur = s[1:]
    prev_fin = fin[:-1]
    cur_fin = fin[1:]
    changed = np.zeros(cur.shape[0], dtype=bool)
    both = prev_fin & cur_fin
    changed[both] = cur[both] != prev[both]
    flag[1:] = cur_fin & (~prev_fin | changed)
    return flag


def tenor_z(share, window=WINDOW):
    """(T,) float: z of each auction session vs the previous `window` auction sessions; NaN elsewhere."""
    s = np.asarray(share, dtype=float)
    flag = auction_flags(s)
    z = np.full(s.shape[0], np.nan)
    rows = np.flatnonzero(flag)
    vals = s[rows]
    for i in range(window, rows.shape[0]):
        hist = vals[i - window:i]
        sd = float(np.std(hist, ddof=1))
        if not np.isfinite(sd) or sd <= 0.0:
            continue
        z[rows[i]] = (vals[i] - float(np.mean(hist))) / sd
    return z


def session_score(data):
    """(T,) float: S(d) = mean of defined tenor z on auction sessions; NaN on other sessions."""
    zs = np.vstack([tenor_z(data.series[DATASET + "." + t + ".dealer_share"]) for t in TENORS])
    cnt = np.isfinite(zs).sum(axis=0)
    tot = np.where(np.isfinite(zs), zs, 0.0).sum(axis=0)
    S = np.full(zs.shape[1], np.nan)
    ok = cnt > 0
    S[ok] = tot[ok] / cnt[ok]
    return S


def event_sides(S, k):
    """(T,) float: -1 high takedown (credit short), +1 low takedown (credit long), 0 no event."""
    side = np.zeros(S.shape[0])
    fin = np.isfinite(S)
    side[fin & (S >= k)] = -1.0
    side[fin & (S <= -k)] = 1.0
    return side


def held_side(event_side, hold_days):
    """(T,) float: credit-leg side held after the close of row t (new event restarts the clock)."""
    T = event_side.shape[0]
    out = np.zeros(T)
    cur = 0.0
    left = 0
    for t in range(T):
        e = event_side[t]
        if e != 0.0:
            cur = e
            left = hold_days
        if left > 0:
            out[t] = cur
            left -= 1
        else:
            cur = 0.0
    return out


def leg_weights(data, names, leg_side):
    """(T, n) weights of one leg: 0.5 * side split equally over instruments with a price on row t."""
    cols = [data.col(n) for n in names]
    close = np.asarray(data.close, dtype=float)[:, cols]
    has = np.isfinite(close) & (close > 0)
    if data.listed is not None:
        has &= np.asarray(data.listed, dtype=bool)[:, cols]
    n = has.sum(axis=1)
    per = np.where(n > 0, 0.5 / np.maximum(n, 1), 0.0)
    return cols, has * (per * leg_side)[:, None]


def target_weights(data, params):
    hold_days = int(params["hold_days"])
    k = float(params["k"])
    T = len(data.dates)
    N = len(data.instruments)

    S = session_score(data)
    side = held_side(event_sides(S, k), hold_days)   # credit-leg side

    w = np.zeros((T, N))
    c_cols, c_w = leg_weights(data, CREDIT, side)
    t_cols, t_w = leg_weights(data, TREASURY, -side)
    w[:, c_cols] = c_w
    w[:, t_cols] = t_w
    return w
