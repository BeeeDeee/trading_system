import re
import datetime

BASE = "https://raw.githubusercontent.com/gerrymanoim/exchange_calendars/master/tests/resources/"
# MIC used by the lab -> calendar name in the exchange_calendars repository (tests/resources/<name>.csv).
# Only exchanges whose session file reaches past the 2021-01-01 holdout start are kept.
EXCHANGES = [("BVMF", "bvmf"), ("XLIM", "xlim"), ("XSHG", "xshg"), ("XCSE", "xcse"), ("MISX", "xmos")]
D = datetime.date
ONE = datetime.timedelta(days=1)
FIRST_ROW = D(2001, 1, 2)
LAST_ROW = D(2026, 11, 30)   # last emitted XNYS session (no clock allowed in the fetcher)
SPECIAL_CLOSURES = [D(2001, 9, 11), D(2001, 9, 12), D(2001, 9, 13), D(2001, 9, 14), D(2004, 6, 11),
                    D(2007, 1, 2), D(2012, 10, 29), D(2012, 10, 30), D(2018, 12, 5), D(2025, 1, 9)]


def easter(y):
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
    day = ((h + l - 7 * m + 114) % 31) + 1
    return D(y, month, day)


def nth_weekday(y, month, weekday, n):
    first = D(y, month, 1)
    off = (weekday - first.weekday()) % 7
    return first + datetime.timedelta(days=off + 7 * (n - 1))


def last_weekday(y, month, weekday):
    nxt = D(y + 1, 1, 1) if month == 12 else D(y, month + 1, 1)
    d = nxt - ONE
    while d.weekday() != weekday:
        d -= ONE
    return d


def observed(d, saturday_counts):
    # holiday on Sunday -> Monday; on Saturday -> Friday (or nothing for New Year)
    if d.weekday() == 6:
        return d + ONE
    if d.weekday() == 5:
        return d - ONE if saturday_counts else None
    return d


def nyse_holidays(y):
    hs = set()
    ny = observed(D(y, 1, 1), False)
    if ny:
        hs.add(ny)
    hs.add(nth_weekday(y, 1, 0, 3))                # Martin Luther King Jr. Day
    hs.add(nth_weekday(y, 2, 0, 3))                # Washington's Birthday
    hs.add(easter(y) - datetime.timedelta(days=2))  # Good Friday
    hs.add(last_weekday(y, 5, 0))                  # Memorial Day
    if y >= 2022:
        hs.add(observed(D(y, 6, 19), True))        # Juneteenth
    hs.add(observed(D(y, 7, 4), True))             # Independence Day
    hs.add(nth_weekday(y, 9, 0, 1))                # Labor Day
    hs.add(nth_weekday(y, 11, 3, 4))               # Thanksgiving
    hs.add(observed(D(y, 12, 25), True))           # Christmas
    return hs


def parse_dates(body):
    out = set()
    for line in body.decode("utf-8", "replace").splitlines():
        m = re.match(r"\s*(\d{4})-(\d{2})-(\d{2})", line)
        if m:
            out.add(D(int(m.group(1)), int(m.group(2)), int(m.group(3))))
    return out


def fetch(get):
    # XNYS sessions by rule, verified against the library's own XNYS session file where it exists
    closed = set(SPECIAL_CLOSURES)
    for y in range(2000, 2028):
        closed |= nyse_holidays(y)
    start = D(2000, 12, 1)
    end = D(2027, 1, 31)
    sessions = []
    d = start
    while d <= end:
        if d.weekday() < 5 and d not in closed:
            sessions.append(d)
        d += ONE

    ref = parse_dates(get(BASE + "xnys.csv"))
    lo = max(start, min(ref))
    hi = max(ref)
    mine = set(x for x in sessions if lo <= x <= hi)
    theirs = set(x for x in ref if lo <= x <= hi)
    if mine != theirs:
        diff = sorted(mine ^ theirs)
        raise ValueError("XNYS rule calendar differs from library on %d dates, first: %s"
                         % (len(diff), [x.isoformat() for x in diff[:12]]))

    rows = []
    for mic, name in EXCHANGES:
        allds = parse_dates(get(BASE + name + ".csv"))
        e0 = min(allds)
        e1 = max(allds)
        sess = set(x for x in allds if x.weekday() < 5)   # weekends of the exchange are never sessions
        for i in range(1, len(sessions) - 1):
            day = sessions[i]
            if day < FIRST_ROW or day > LAST_ROW:
                continue
            prev = sessions[i - 1]
            nxt = sessions[i + 1]
            if prev < e0 or nxt > e1:
                continue
            anchored = 0.0
            x = prev + ONE
            while x <= day:
                if x in sess:
                    anchored = 1.0
                    break
                x += ONE
            closed_next = 1.0
            x = day + ONE
            while x <= nxt:
                if x in sess:
                    closed_next = 0.0
                    break
                x += ONE
            iso = day.isoformat()
            rows.append((iso, mic + ".closed_next", closed_next))
            rows.append((iso, mic + ".anchored", anchored))
    return rows
