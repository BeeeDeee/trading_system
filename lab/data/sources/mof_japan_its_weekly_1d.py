import csv
import io
import re
import datetime

URL = "https://www.mof.go.jp/policy/international_policy/reference/itn_transactions_in_securities/week.csv"
D = datetime.date
ONE = datetime.timedelta(days=1)


def _nth_weekday(y, m, wd, n):
    d = D(y, m, 1)
    d = d + datetime.timedelta(days=(wd - d.weekday()) % 7)
    return d + datetime.timedelta(days=7 * (n - 1))


def _last_weekday(y, m, wd):
    d = D(y + (1 if m == 12 else 0), 1 if m == 12 else m + 1, 1) - ONE
    return d - datetime.timedelta(days=(d.weekday() - wd) % 7)


def _easter(y):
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
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = (h + l - 7 * m + 114) % 31 + 1
    return D(y, month, day)


_JP = {}


def _jp_holidays(y):
    if y in _JP:
        return _JP[y]
    s = set()
    s.add(D(y, 1, 1))
    s.add(_nth_weekday(y, 1, 0, 2))
    s.add(D(y, 2, 11))
    if y >= 2020:
        s.add(D(y, 2, 23))
    if y <= 2018:
        s.add(D(y, 12, 23))
    t = int(20.8431 + 0.242194 * (y - 1980) - ((y - 1980) // 4))
    s.add(D(y, 3, t))
    t = int(23.2488 + 0.242194 * (y - 1980) - ((y - 1980) // 4))
    s.add(D(y, 9, t))
    s.add(D(y, 4, 29))
    s.add(D(y, 5, 3))
    s.add(D(y, 5, 4))
    s.add(D(y, 5, 5))
    if y == 2020:
        s.add(D(2020, 7, 23))
        s.add(D(2020, 7, 24))
        s.add(D(2020, 8, 10))
    elif y == 2021:
        s.add(D(2021, 7, 22))
        s.add(D(2021, 7, 23))
        s.add(D(2021, 8, 8))
    else:
        s.add(_nth_weekday(y, 7, 0, 3))
        if y >= 2016:
            s.add(D(y, 8, 11))
        s.add(_nth_weekday(y, 10, 0, 2))
    s.add(_nth_weekday(y, 9, 0, 3))
    s.add(D(y, 11, 3))
    s.add(D(y, 11, 23))
    if y == 2019:
        s.add(D(2019, 4, 30))
        s.add(D(2019, 5, 1))
        s.add(D(2019, 5, 2))
        s.add(D(2019, 10, 22))
    base = sorted(s)
    for d in base:
        if d.weekday() == 6:
            e = d + ONE
            while e in s:
                e = e + ONE
            s.add(e)
    d = D(y, 1, 2)
    while d.year == y:
        if d not in s and d.weekday() != 6 and (d - ONE) in s and (d + ONE) in s:
            s.add(d)
        d = d + ONE
    _JP[y] = s
    return s


def _jp_bday(d):
    if d.weekday() >= 5:
        return False
    if (d.month == 12 and d.day >= 29) or (d.month == 1 and d.day <= 3):
        return False
    return d not in _jp_holidays(d.year)


_NY = {}
_NY_SPECIAL = {D(2007, 1, 2), D(2012, 10, 29), D(2012, 10, 30), D(2018, 12, 5), D(2025, 1, 9)}


def _observed(d):
    if d.weekday() == 5:
        return d - ONE
    if d.weekday() == 6:
        return d + ONE
    return d


def _ny_holidays(y):
    if y in _NY:
        return _NY[y]
    s = set()
    if D(y, 1, 1).weekday() != 5:
        s.add(_observed(D(y, 1, 1)))
    s.add(_nth_weekday(y, 1, 0, 3))
    s.add(_nth_weekday(y, 2, 0, 3))
    s.add(_easter(y) - datetime.timedelta(days=2))
    s.add(_last_weekday(y, 5, 0))
    if y >= 2022:
        s.add(_observed(D(y, 6, 19)))
    s.add(_observed(D(y, 7, 4)))
    s.add(_nth_weekday(y, 9, 0, 1))
    s.add(_nth_weekday(y, 11, 3, 4))
    s.add(_observed(D(y, 12, 25)))
    _NY[y] = s
    return s


def _ny_session(d):
    if d.weekday() >= 5:
        return False
    if d in _NY_SPECIAL:
        return False
    return d not in _ny_holidays(d.year)


def _next_session(d):
    while not _ny_session(d):
        d = d + ONE
    return d


def _release_date(week_end):
    """4th Japanese business day of the following Mon-Fri week; if that week has
    fewer than 4 business days, the 4th business day of the next week."""
    mon = week_end + ONE
    while mon.weekday() != 0:
        mon = mon + ONE
    for _ in range(6):
        days = [mon + datetime.timedelta(days=k) for k in range(7)]
        bd = [x for x in days if _jp_bday(x)]
        if len(bd) >= 4:
            return bd[3]
        mon = mon + datetime.timedelta(days=7)
    return None


def _num(s):
    t = s.replace(",", "").replace(" ", "").replace("　", "").strip()
    if t in ("", "-", "--"):
        return None
    try:
        return float(t)
    except ValueError:
        return None


def fetch(get):
    body = get(URL)
    txt = body.decode("cp932")
    rows = csv.reader(io.StringIO(txt))
    weeks = []
    pat = re.compile(r"^\s*(\d{4})\s*[．\.]\s*(\d{1,2})\s*[．\.]\s*(\d{1,2})\s*[～~]")
    for r in rows:
        if len(r) < 7:
            continue
        m = pat.match(r[0])
        if not m:
            continue
        try:
            start = D(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            continue
        eq = _num(r[3])
        lt = _num(r[6])
        if eq is None or lt is None:
            continue
        weeks.append((start, eq, lt))
    weeks.sort()
    out = []
    taken = set()
    seen_start = set()
    for start, eq, lt in weeks:
        if start in seen_start:
            continue
        seen_start.add(start)
        rel = _release_date(start + datetime.timedelta(days=6))
        if rel is None:
            continue
        d = _next_session(rel)
        while d in taken:
            d = _next_session(d + ONE)
        taken.add(d)
        ds = d.isoformat()
        out.append((ds, "out_equity", eq))
        out.append((ds, "out_ltdebt", lt))
    return out
