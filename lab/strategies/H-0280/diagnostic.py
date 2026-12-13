"""H-0280 mechanism test: mark the carry legs after every close d with a release on d+2."""
import numpy as np

CAL_KEYS = ("next_cpi_sessions", "next_empsit_sessions", "next_fomc_sessions")
CAL_DS = "macro_release_calendar_1d"
YLD_DS = "fred_oecd_10y_yields_1d"
TRUSTS = (
    ("FXA", "AU"),
    ("FXB", "GB"),
    ("FXC", "CA"),
    ("FXE", "DE"),
    ("FXF", "CH"),
    ("FXY", "JP"),
)


def events(data, params):
    n_legs = int(params["n_legs"])
    T = len(data.dates)
    N = len(data.instruments)
    cols = np.array([data.col(name) for name, _ in TRUSTS], dtype=int)

    start = np.zeros(T, dtype=bool)
    for key in CAL_KEYS:
        x = np.asarray(data.series[CAL_DS + "." + key], dtype=float)
        with np.errstate(invalid="ignore"):
            start |= np.isfinite(x) & (x == 2.0)

    Y = np.column_stack([np.asarray(data.series[YLD_DS + "." + k], dtype=float) for _, k in TRUSTS])
    finite = np.isfinite(Y)
    stamped = np.logical_or.accumulate(finite.any(axis=1))
    tradable = np.asarray(data.tradable, dtype=bool)[:, cols]
    elig = finite & tradable
    if data.universe is not None:
        elig &= np.asarray(data.universe, dtype=bool)[:, cols]
    n_elig = elig.sum(axis=1)
    valid = start & stamped & (n_elig >= 2 * n_legs) & (n_legs >= 1)

    mask = np.zeros((T, N), dtype=bool)
    side = np.zeros((T, N), dtype=float)
    key = np.where(elig, -Y, np.inf)
    order = np.argsort(key, axis=1, kind="stable")
    for d in np.nonzero(valid)[0]:
        ne = int(n_elig[d])
        o = order[d, :ne]
        longs = cols[o[:n_legs]]
        shorts = cols[o[ne - n_legs:ne]]
        mask[d, longs] = True
        side[d, longs] = 1.0
        mask[d, shorts] = True
        side[d, shorts] = -1.0
    return mask, side
