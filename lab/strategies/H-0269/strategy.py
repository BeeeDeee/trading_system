"""H-0269 Month-end dash for cash offset by settlement convention.

60/40 SPY/IEF core. k(s) = XNYS sessions from session s to the last XNYS session of s's month,
computed from a rule-based XNYS calendar of scheduled holidays (never from the data rows).
Weights decided after the close of row t are for the next XNYS session s (held from its open):
  dash phase    4 <= k(s) <= 3 + dash_len : SPY 0.60 - tilt, IEF 0.40, SHY tilt
  offset phase  k(s) in {2, 3}            : SPY 0.60 + tilt, IEF 0.40 - tilt
  otherwise                               : SPY 0.60, IEF 0.40
TLT, SHV, BIL are never traded.
"""
import numpy as np

PARAMS = {"dash_len": 4, "tilt": 0.3}


# ---------------------------------------------------------------- calendar arithmetic (integer days since epoch)

def civil_to_days(y, m, d):
    """Days since the Unix epoch of the proleptic Gregorian date (y, m, d). Works on ints or int arrays."""
    y = np.asarray(y, dtype=np.int64)
    m = np.asarray(m, dtype=np.int64)
    d = np.asarray(d, dtype=np.int64)
    y = y - (m <= 2)
    era = y // 400
    yoe = y - era * 400
    mp = (m + 9) % 12
    doy = (153 * mp + 2) // 5 + d - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - 719468


def days_to_civil(z):
    """Inverse of civil_to_days: returns (year, month, day) int64 arrays."""
    z = np.asarray(z, dtype=np.int64) + 719468
    era = z // 146097
    doe = z - era * 146097
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    y = yoe + era * 400
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    d = doy - (153 * mp + 2) // 5 + 1
    m = np.where(mp < 10, mp + 3, mp - 9)
    y = y + (m <= 2)
    return y, m, d


def weekday(z):
    """Monday = 0 ... Sunday = 6 (the Unix epoch day was a Thursday)."""
    return (np.asarray(z, dtype=np.int64) + 3) % 7


def _nth_weekday(y, m, wd, n):
    first = int(civil_to_days(y, m, 1))
    return first + (wd - int(weekday(first))) % 7 + 7 * (n - 1)


def _last_weekday(y, m, wd):
    nm_y, nm_m = (y + 1, 1) if m == 12 else (y, m + 1)
    last = int(civil_to_days(nm_y, nm_m, 1)) - 1
    return last - (int(weekday(last)) - wd) % 7


def _observed(y, m, d, allow_saturday_shift=True):
    z = int(civil_to_days(y, m, d))
    wd = int(weekday(z))
    if wd == 5:
        return z - 1 if allow_saturday_shift else None
    if wd == 6:
        return z + 1
    return z


def _good_friday(y):
    a = y % 19
    b = y // 100
    c = y % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    ll = (32 + 2 * e + 2 * i - h - k) % 7
    mm = (a + 11 * h + 22 * ll) // 451
    month = (h + ll - 7 * mm + 114) // 31
    day = (h + ll - 7 * mm + 114) % 31 + 1
    return int(civil_to_days(y, month, day)) - 2


def xnys_holidays(year):
    """Regular scheduled full-day NYSE holidays of one year (integer days)."""
    hol = []
    ny = _observed(year, 1, 1, allow_saturday_shift=False)   # Sat Jan 1: no Friday closure (NYSE rule)
    if ny is not None:
        hol.append(ny)
    if year >= 1998:
        hol.append(_nth_weekday(year, 1, 0, 3))              # Martin Luther King Jr. Day
    hol.append(_nth_weekday(year, 2, 0, 3))                  # Washington's Birthday
    hol.append(_good_friday(year))                           # Good Friday
    hol.append(_last_weekday(year, 5, 0))                    # Memorial Day
    if year >= 2022:
        hol.append(_observed(year, 6, 19))                   # Juneteenth
    hol.append(_observed(year, 7, 4))                        # Independence Day
    hol.append(_nth_weekday(year, 9, 0, 1))                  # Labor Day
    hol.append(_nth_weekday(year, 11, 3, 4))                 # Thanksgiving
    hol.append(_observed(year, 12, 25))                      # Christmas
    return hol


def xnys_sessions(y0, y1):
    """Sorted int64 array of XNYS sessions (scheduled-holiday calendar) from Jan 1 of y0 to Dec 31 of y1."""
    start = int(civil_to_days(y0, 1, 1))
    stop = int(civil_to_days(y1 + 1, 1, 1))
    days = np.arange(start, stop, dtype=np.int64)
    days = days[weekday(days) < 5]
    hol = []
    for yr in range(y0, y1 + 1):
        hol.extend(xnys_holidays(yr))
    return days[~np.isin(days, np.asarray(hol, dtype=np.int64))]


def session_calendar(dates):
    """For the date panel: sessions S, the per-session k (sessions to month's last session)."""
    dn = np.asarray(dates).astype(np.int64)
    y, _, _ = days_to_civil(dn)
    y0 = int(y.min()) if dn.size else 1970
    y1 = (int(y.max()) if dn.size else 1970) + 1          # one extra year: the next session's month is complete
    S = xnys_sessions(y0, y1)
    sy, sm, _ = days_to_civil(S)
    mid = sy * 12 + sm
    last_idx = np.searchsorted(mid, mid, side="right") - 1
    k_sess = last_idx - np.arange(S.size)
    return dn, S, k_sess


def k_of_next_session(dates):
    """k of the next XNYS session strictly after each row's date (the session the decision is held over)."""
    dn, S, k_sess = session_calendar(dates)
    nxt = np.searchsorted(S, dn, side="right")
    return k_sess[nxt]


def k_of_own_session(dates):
    """k of the row's own date if it is an XNYS session, else -1."""
    dn, S, k_sess = session_calendar(dates)
    idx = np.searchsorted(S, dn, side="left")
    idx_c = np.minimum(idx, S.size - 1)
    is_sess = S[idx_c] == dn
    return np.where(is_sess, k_sess[idx_c], -1)


# ---------------------------------------------------------------- strategy

def target_weights(data, params):
    x = float(params["tilt"])
    w = int(params["dash_len"])
    T = len(data.dates)
    N = len(data.instruments)
    spy = data.col("SPY")
    ief = data.col("IEF")
    shy = data.col("SHY")

    k = k_of_next_session(data.dates)
    dash = (k >= 4) & (k <= 3 + w)
    offset = (k == 2) | (k == 3)

    W = np.zeros((T, N), dtype=float)
    W[:, spy] = 0.60
    W[:, ief] = 0.40
    W[dash, spy] = 0.60 - x
    W[dash, shy] = x
    W[offset, spy] = 0.60 + x
    W[offset, ief] = 0.40 - x
    return W
