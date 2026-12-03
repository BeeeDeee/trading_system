import numpy as np

PARAMS = {"k_sigma": 0.25, "max_hold": 3}

DATASET = "exchange_holidays_row_1d"
SIGNAL_ETF = "SPY"
VOL_WINDOW = 63

# candidate ETF -> home exchange MIC (card's mapping)
CANDIDATES = (
    ("EWZ", "BVMF"), ("ARGT", "XBUE"), ("TUR", "XIST"), ("EIS", "XTAE"),
    ("RSX", "MISX"), ("EPOL", "XWAR"), ("GREK", "XATH"), ("EPU", "XLIM"),
    ("ASHR", "XSHG"), ("NORW", "XOSL"), ("EDEN", "XCSE"), ("KSA", "XSAU"),
    ("QAT", "DSMD"), ("UAE", "XDFM"), ("EGPT", "XCAI"), ("VNM", "XSTC"),
)
# MICs the ingested dataset provides (catalog fields): must be present, fail loudly otherwise
REQUIRED_MICS = ("BVMF", "MISX", "XCSE", "XLIM", "XSHG")
PEERS = ("EWG", "EWU", "EWQ", "EWC", "EWL", "EWN", "EWD", "EWP")


def spy_signal(data):
    """r_spy(t) and sigma(t) = sample std of r_spy over the 63 sessions ending t (NaN until full)."""
    s = data.col(SIGNAL_ETF)
    r = (1.0 + data.ret_co[:, s].astype(float)) * (1.0 + data.ret_oc[:, s].astype(float)) - 1.0
    T = r.shape[0]
    sigma = np.full(T, np.nan)
    if T >= VOL_WINDOW:
        win = np.lib.stride_tricks.sliding_window_view(r, VOL_WINDOW)
        sigma[VOL_WINDOW - 1:] = np.std(win, axis=1, ddof=1)   # NaN if any NaN in the window
    return r, sigma


def mic_flags(data):
    """Per candidate (in CANDIDATES order): anchored==1, anchored==0 and closed_next==1 as bool arrays.
    A MIC without a key in the dataset is never closed (never marked, never 'anchored' needed)."""
    for mic in REQUIRED_MICS:
        data.series[DATASET + "." + mic + ".anchored"]
        data.series[DATASET + "." + mic + ".closed_next"]
    T = len(data.dates)
    out = []
    for etf, mic in CANDIDATES:
        ka = DATASET + "." + mic + ".anchored"
        kc = DATASET + "." + mic + ".closed_next"
        if ka in data.series and kc in data.series:
            a = np.asarray(data.series[ka], dtype=float)
            c = np.asarray(data.series[kc], dtype=float)
            # 0/1 flags read with a 0.5 cut (exact on 0/1 data); NaN -> all False
            out.append((a >= 0.5, a < 0.5, c >= 0.5))
        else:
            z = np.zeros(T, dtype=bool)
            out.append((z, z, z))
    return out


def has_price(data):
    close = np.asarray(data.close, dtype=float)
    return np.isfinite(close) & np.asarray(data.listed, dtype=bool) & np.asarray(data.tradable, dtype=bool)


def event_matrix(data, params):
    """(T, N) bool event mask and (T, N) side for the candidate ETFs (point-in-time, rows <= t)."""
    k = float(params["k_sigma"])
    r, sigma = spy_signal(data)
    T, N = len(data.dates), len(data.instruments)
    big = np.isfinite(sigma) & np.isfinite(r) & (np.abs(r) >= k * sigma) & (r != 0.0)
    side_t = -np.sign(np.where(np.isfinite(r), r, 0.0))
    priced = has_price(data)
    mask = np.zeros((T, N), dtype=bool)
    side = np.zeros((T, N), dtype=float)
    for (etf, mic), (anch, unanch, cnext) in zip(CANDIDATES, mic_flags(data)):
        j = data.col(etf)
        ev = unanch & cnext & big & priced[:, j]
        mask[:, j] = ev
        side[:, j] = np.where(ev, side_t, 0.0)
    return mask, side


def target_weights(data, params):
    max_hold = int(params["max_hold"])
    mask, side = event_matrix(data, params)
    flags = mic_flags(data)
    T, N = len(data.dates), len(data.instruments)
    cand_cols = [data.col(etf) for etf, _ in CANDIDATES]
    anchored = [f[0] for f in flags]
    peer_cols = np.array([data.col(p) for p in PEERS])
    peer_ok = np.asarray(data.tradable, dtype=bool)[:, peer_cols] & np.isfinite(
        np.asarray(data.close, dtype=float)[:, peer_cols])

    w = np.zeros((T, N), dtype=float)
    open_entry = [-1] * len(CANDIDATES)   # event row of the open slot, -1 = none
    open_side = [0.0] * len(CANDIDATES)
    for t in range(T):
        # exits: first session s > entry with anchored(s) = 1, or max_hold sessions held
        for i in range(len(CANDIDATES)):
            e = open_entry[i]
            if e >= 0 and (anchored[i][t] or t - e >= max_hold):
                open_entry[i] = -1
                open_side[i] = 0.0
        # entries: one slot per ETF, a new event while the slot is open does nothing
        for i, j in enumerate(cand_cols):
            if open_entry[i] < 0 and mask[t, j]:
                open_entry[i] = t
                open_side[i] = side[t, j]
        n_open = sum(1 for e in open_entry if e >= 0)
        if n_open == 0:
            continue
        scale = 1.0 / n_open
        pk = peer_cols[peer_ok[t]]
        for i, j in enumerate(cand_cols):
            if open_entry[i] < 0:
                continue
            sd = open_side[i]
            w[t, j] += sd * 0.5 * scale
            if len(pk) > 0:
                w[t, pk] += -sd * 0.5 * scale / len(pk)
    return w
