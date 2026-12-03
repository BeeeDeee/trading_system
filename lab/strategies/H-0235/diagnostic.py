import numpy as np

# Same event definition as strategy.py (copied: the diagnostic is a separate file).
DATASET = "exchange_holidays_row_1d"
SIGNAL_ETF = "SPY"
VOL_WINDOW = 63
CANDIDATES = (
    ("EWZ", "BVMF"), ("ARGT", "XBUE"), ("TUR", "XIST"), ("EIS", "XTAE"),
    ("RSX", "MISX"), ("EPOL", "XWAR"), ("GREK", "XATH"), ("EPU", "XLIM"),
    ("ASHR", "XSHG"), ("NORW", "XOSL"), ("EDEN", "XCSE"), ("KSA", "XSAU"),
    ("QAT", "DSMD"), ("UAE", "XDFM"), ("EGPT", "XCAI"), ("VNM", "XSTC"),
)
REQUIRED_MICS = ("BVMF", "MISX", "XCSE", "XLIM", "XSHG")


def events(data, params):
    """CLOSED-INSIDE candidate on t and |r_spy(t)| >= k_sigma * sigma63(t); side = -sign(r_spy(t))."""
    k = float(params["k_sigma"])
    s = data.col(SIGNAL_ETF)
    r = (1.0 + data.ret_co[:, s].astype(float)) * (1.0 + data.ret_oc[:, s].astype(float)) - 1.0
    T, N = len(data.dates), len(data.instruments)
    sigma = np.full(T, np.nan)
    if T >= VOL_WINDOW:
        win = np.lib.stride_tricks.sliding_window_view(r, VOL_WINDOW)
        sigma[VOL_WINDOW - 1:] = np.std(win, axis=1, ddof=1)
    big = np.isfinite(sigma) & np.isfinite(r) & (np.abs(r) >= k * sigma) & (r != 0.0)
    side_t = -np.sign(np.where(np.isfinite(r), r, 0.0))
    close = np.asarray(data.close, dtype=float)
    priced = np.isfinite(close) & np.asarray(data.listed, dtype=bool) & np.asarray(data.tradable, dtype=bool)
    if data.universe is not None:
        priced = priced & np.asarray(data.universe, dtype=bool)

    for mic in REQUIRED_MICS:
        data.series[DATASET + "." + mic + ".anchored"]
        data.series[DATASET + "." + mic + ".closed_next"]

    mask = np.zeros((T, N), dtype=bool)
    side = np.zeros((T, N), dtype=float)
    for etf, mic in CANDIDATES:
        j = data.col(etf)
        ka = DATASET + "." + mic + ".anchored"
        kc = DATASET + "." + mic + ".closed_next"
        if not (ka in data.series and kc in data.series):
            continue   # no key in the dataset: never marked (card rule)
        a = np.asarray(data.series[ka], dtype=float)
        c = np.asarray(data.series[kc], dtype=float)
        ev = (a < 0.5) & (c >= 0.5) & big & priced[:, j]   # 0/1 flags, 0.5 cut; NaN -> False
        mask[:, j] = ev
        side[:, j] = np.where(ev, side_t, 0.0)
    return mask, side
