"""H-0269 mechanism event: after the close of session T-4 (k = 4 on the rule-based XNYS calendar),
SPY +1, IEF -1, TLT -1. SHY, SHV, BIL never marked (cash-like peers).
The calendar code is a copy of strategy.py (diagnostic.py must be self-contained)."""
import numpy as np


def civil_to_days(y, m, d):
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
    hol = []
    ny = _observed(year, 1, 1, allow_saturday_shift=False)
    if ny is not None:
        hol.append(ny)
    if year >= 1998:
        hol.append(_nth_weekday(year, 1, 0, 3))
    hol.append(_nth_weekday(year, 2, 0, 3))
    hol.append(_good_friday(year))
    hol.append(_last_weekday(year, 5, 0))
    if year >= 2022:
        hol.append(_observed(year, 6, 19))
    hol.append(_observed(year, 7, 4))
    hol.append(_nth_weekday(year, 9, 0, 1))
    hol.append(_nth_weekday(year, 11, 3, 4))
    hol.append(_observed(year, 12, 25))
    return hol


def xnys_sessions(y0, y1):
    start = int(civil_to_days(y0, 1, 1))
    stop = int(civil_to_days(y1 + 1, 1, 1))
    days = np.arange(start, stop, dtype=np.int64)
    days = days[weekday(days) < 5]
    hol = []
    for yr in range(y0, y1 + 1):
        hol.extend(xnys_holidays(yr))
    return days[~np.isin(days, np.asarray(hol, dtype=np.int64))]


def k_of_own_session(dates):
    """k of the row's own date (sessions to the month's last XNYS session) if it is a session, else -1."""
    dn = np.asarray(dates).astype(np.int64)
    y, _, _ = days_to_civil(dn)
    y0 = int(y.min()) if dn.size else 1970
    y1 = (int(y.max()) if dn.size else 1970) + 1
    S = xnys_sessions(y0, y1)
    sy, sm, _ = days_to_civil(S)
    mid = sy * 12 + sm
    k_sess = (np.searchsorted(mid, mid, side="right") - 1) - np.arange(S.size)
    idx = np.minimum(np.searchsorted(S, dn, side="left"), S.size - 1)
    return np.where(S[idx] == dn, k_sess[idx], -1)


def events(data, params):
    T = len(data.dates)
    N = len(data.instruments)
    day = k_of_own_session(data.dates) == 4

    mask = np.zeros((T, N), dtype=bool)
    side = np.zeros((T, N), dtype=float)
    for name, sgn in (("SPY", 1.0), ("IEF", -1.0), ("TLT", -1.0)):
        j = data.col(name)
        mask[:, j] = day
        side[:, j] = sgn

    mask &= np.asarray(data.tradable, dtype=bool)
    if data.universe is not None:
        mask &= np.asarray(data.universe, dtype=bool)
    side = np.where(mask, side, 0.0)
    return mask, side
