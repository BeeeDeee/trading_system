import json
import re
import datetime

URL = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/od/auctions_query"
TENORS = (5, 7, 10, 20, 30)
SPECIAL_CLOSURES = {
    datetime.date(2001, 9, 11), datetime.date(2001, 9, 12), datetime.date(2001, 9, 13),
    datetime.date(2001, 9, 14), datetime.date(2004, 6, 11), datetime.date(2007, 1, 2),
    datetime.date(2012, 10, 29), datetime.date(2012, 10, 30), datetime.date(2018, 12, 5),
    datetime.date(2025, 1, 9),
}


def _nth_weekday(year, month, weekday, n):
    d = datetime.date(year, month, 1)
    d += datetime.timedelta(days=(weekday - d.weekday()) % 7)
    return d + datetime.timedelta(days=7 * (n - 1))


def _last_weekday(year, month, weekday):
    if month == 12:
        d = datetime.date(year + 1, 1, 1) - datetime.timedelta(days=1)
    else:
        d = datetime.date(year, month + 1, 1) - datetime.timedelta(days=1)
    return d - datetime.timedelta(days=(d.weekday() - weekday) % 7)


def _easter(year):
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = (h + l - 7 * m + 114) % 31 + 1
    return datetime.date(year, month, day)


def _holidays(year):
    hs = set()
    # New Year: Sunday -> Monday; Saturday is not observed on Friday (NYSE rule)
    ny = datetime.date(year, 1, 1)
    if ny.weekday() == 6:
        ny = datetime.date(year, 1, 2)
    if ny.weekday() != 5:
        hs.add(ny)
    hs.add(_nth_weekday(year, 1, 0, 3))
    hs.add(_nth_weekday(year, 2, 0, 3))
    hs.add(_easter(year) - datetime.timedelta(days=2))
    hs.add(_last_weekday(year, 5, 0))
    if year >= 2022:
        jt = datetime.date(year, 6, 19)
        if jt.weekday() == 5:
            jt -= datetime.timedelta(days=1)
        elif jt.weekday() == 6:
            jt += datetime.timedelta(days=1)
        hs.add(jt)
    for month, day in ((7, 4), (12, 25)):
        d = datetime.date(year, month, day)
        if d.weekday() == 5:
            d -= datetime.timedelta(days=1)
        elif d.weekday() == 6:
            d += datetime.timedelta(days=1)
        hs.add(d)
    hs.add(_nth_weekday(year, 9, 0, 1))
    hs.add(_nth_weekday(year, 11, 3, 4))
    return hs


_HCACHE = {}


def _is_session(d):
    if d.weekday() >= 5 or d in SPECIAL_CLOSURES:
        return False
    if d.year not in _HCACHE:
        _HCACHE[d.year] = _holidays(d.year)
    return d not in _HCACHE[d.year]


def _next_session(d):
    while not _is_session(d):
        d += datetime.timedelta(days=1)
    return d


def _num(v):
    if v is None:
        return None
    s = str(v).strip().replace(",", "")
    if s == "" or s.lower() in ("null", "none", "nan"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _tenor(term):
    if term is None:
        return None
    s = str(term)
    y = re.search(r"(\d+)\s*-?\s*Year", s, re.I)
    m = re.search(r"(\d+)\s*-?\s*Month", s, re.I)
    w = re.search(r"(\d+)\s*-?\s*(Week|Day)", s, re.I)
    if w or (y is None and m is None):
        return None
    months = (int(y.group(1)) * 12 if y else 0) + (int(m.group(1)) if m else 0)
    best = None
    for t in TENORS:
        diff = abs(months - 12 * t)
        if diff < 12 and (best is None or diff < best[0]):
            best = (diff, t)
    return None if best is None else best[1]


def fetch(get):
    records = []
    page = 1
    while page <= 60:
        body = get(URL, params={
            "filter": "security_type:in:(Note,Bond)",
            "sort": "auction_date",
            "page[size]": "10000",
            "page[number]": str(page),
        })
        obj = json.loads(body)
        data = obj.get("data", [])
        records.extend(data)
        total_pages = 1
        meta = obj.get("meta")
        if isinstance(meta, dict):
            total_pages = int(meta.get("total-pages", 1) or 1)
        if page >= total_pages or not data:
            break
        page += 1

    cand = {}
    for r in records:
        if r.get("security_type") not in ("Note", "Bond"):
            continue
        if str(r.get("tips", "")).strip().lower() == "yes":
            continue
        if str(r.get("floating_rate", "")).strip().lower() == "yes":
            continue
        if str(r.get("inflation_index_security", "")).strip().lower() == "yes":
            continue
        t = _tenor(r.get("original_security_term"))
        if t is None:
            continue
        ad = str(r.get("auction_date", ""))[:10]
        try:
            d = datetime.date(int(ad[0:4]), int(ad[5:7]), int(ad[8:10]))
        except ValueError:
            continue
        pd_acc = _num(r.get("primary_dealer_accepted"))
        if pd_acc is None:
            continue
        comp = _num(r.get("comp_accepted"))
        if comp is None:
            comp = _num(r.get("competitive_accepted"))
        if comp is None or comp <= 0:
            di = _num(r.get("direct_bidder_accepted"))
            ind = _num(r.get("indirect_bidder_accepted"))
            if di is None or ind is None:
                continue
            comp = pd_acc + di + ind
        if comp <= 0:
            continue
        share = pd_acc / comp
        if share < 0 or share > 1.0001:
            continue
        key = (_next_session(d), "y%02d.dealer_share" % t)
        cand.setdefault(key, []).append(share)

    rows = []
    for (sess, k), vals in cand.items():
        if len(vals) != 1:
            # two auctions of one term on one session cannot be stored as one value: dropped
            continue
        rows.append((sess.isoformat(), k, vals[0]))
    rows.sort()
    return rows
