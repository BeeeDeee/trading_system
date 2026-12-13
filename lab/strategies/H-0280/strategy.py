"""H-0280: announcement-risk premium in currency carry.

Six G10 currency trusts, long the n_legs highest / short the n_legs lowest home
10-year yield, held across each scheduled CPI, payrolls and FOMC release.
"""
import numpy as np

PARAMS = {"exit_lag": 1, "n_legs": 2}

# trust -> key of its home 10-year yield in fred_oecd_10y_yields_1d (card order = tie-break order)
TRUSTS = (
    ("FXA", "AU"),
    ("FXB", "GB"),
    ("FXC", "CA"),
    ("FXE", "DE"),
    ("FXF", "CH"),
    ("FXY", "JP"),
)
CAL_KEYS = ("next_cpi_sessions", "next_empsit_sessions", "next_fomc_sessions")
CAL_DS = "macro_release_calendar_1d"
YLD_DS = "fred_oecd_10y_yields_1d"


def window_starts(data):
    """(T,) bool: after the close of d a scheduled release falls on session d+2."""
    T = len(data.dates)
    start = np.zeros(T, dtype=bool)
    for key in CAL_KEYS:
        x = np.asarray(data.series[CAL_DS + "." + key], dtype=float)   # missing key raises
        with np.errstate(invalid="ignore"):
            start |= np.isfinite(x) & (x == 2.0)
    return start


def yields_matrix(data):
    """(T, 6) last stamped yield per trust (already aligned point-in-time by the framework)."""
    return np.column_stack(
        [np.asarray(data.series[YLD_DS + "." + key], dtype=float) for _, key in TRUSTS]
    )


def window_books(data, params):
    """Book frozen at every window start d.

    Returns (book (T, N) float, valid (T,) bool). valid[d] means a window starts at d and
    at least 2*n_legs trusts are eligible (finite yield, tradable at d); book[d] is its weights.
    """
    n_legs = int(params["n_legs"])
    T = len(data.dates)
    N = len(data.instruments)
    cols = np.array([data.col(name) for name, _ in TRUSTS], dtype=int)   # missing instrument raises
    K = len(cols)

    start = window_starts(data)
    Y = yields_matrix(data)
    finite = np.isfinite(Y)
    # no window before the first OECD stamp inside the data view (first finite value of any key)
    stamped = np.logical_or.accumulate(finite.any(axis=1))
    tradable = np.asarray(data.tradable, dtype=bool)[:, cols]
    elig = finite & tradable
    if data.universe is not None:
        elig &= np.asarray(data.universe, dtype=bool)[:, cols]
    n_elig = elig.sum(axis=1)
    valid = start & stamped & (n_elig >= 2 * n_legs) & (n_legs >= 1)

    book = np.zeros((T, N), dtype=float)
    w = 0.5 / max(n_legs, 1)
    # rank: highest yield first; ties broken by card order (stable sort)
    key = np.where(elig, -Y, np.inf)
    order = np.argsort(key, axis=1, kind="stable")              # (T, K), eligible first
    rows = np.nonzero(valid)[0]
    for d in rows:
        ne = int(n_elig[d])
        o = order[d, :ne]                                      # eligible trusts, high -> low yield
        longs = cols[o[:n_legs]]
        shorts = cols[o[ne - n_legs:ne]]
        book[d, longs] = w
        book[d, shorts] = -w
    return book, valid


def target_weights(data, params):
    exit_lag = int(params["exit_lag"])
    T = len(data.dates)
    book, valid = window_books(data, params)
    # latest valid window start at or before t (re-rank only at the start of a new window)
    idx = np.where(valid, np.arange(T), -1)
    last = np.maximum.accumulate(idx) if T else idx
    active = (last >= 0) & (np.arange(T) - last <= exit_lag)
    W = np.zeros_like(book)
    W[active] = book[last[active]]
    return W
