import json
import datetime
import statistics

BASE = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/dts/"
OLD_EP = "federal_tax_deposits"
NEW_EP = "deposits_withdrawals_operating_cash"
OLD_TYPE = "Withheld Income and Employment Taxes"
NEW_CATG = "Taxes - Withheld Individual/FICA"
EPOCH = datetime.date(1970, 1, 1)
DEBUG = False

# NYSE special closures (besides the regular holiday rules)
SPECIAL = {
    datetime.date(2001, 9, 11), datetime.date(2001, 9, 12), datetime.date(2001, 9, 13),
    datetime.date(2001, 9, 14), datetime.date(2004, 6, 11), datetime.date(2007, 1, 2),
    datetime.date(2012, 10, 29), datetime.date(2012, 10, 30), datetime.date(2018, 12, 5),
    datetime.date(2025, 1, 9),
}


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
    return datetime.date(y, month, day)


def _nth_weekday(y, month, weekday, n):
    d = datetime.date(y, month, 1)
    d += datetime.timedelta(days=(weekday - d.weekday()) % 7)
    return d + datetime.timedelta(days=7 * (n - 1))


def _last_weekday(y, month, weekday):
    d = datetime.date(y, month + 1, 1) if month < 12 else datetime.date(y + 1, 1, 1)
    d -= datetime.timedelta(days=1)
    return d - datetime.timedelta(days=(d.weekday() - weekday) % 7)


def _observed(d):
    if d.weekday() == 5:
        return d - datetime.timedelta(days=1)
    if d.weekday() == 6:
        return d + datetime.timedelta(days=1)
    return d


_HCACHE = {}


def _holidays(y):
    if y in _HCACHE:
        return _HCACHE[y]
    s = set()
    ny = datetime.date(y, 1, 1)
    if ny.weekday() == 6:
        s.add(ny + datetime.timedelta(days=1))
    elif ny.weekday() != 5:
        s.add(ny)
    s.add(_nth_weekday(y, 1, 0, 3))
    s.add(_nth_weekday(y, 2, 0, 3))
    s.add(_easter(y) - datetime.timedelta(days=2))
    s.add(_last_weekday(y, 5, 0))
    if y >= 2022:
        s.add(_observed(datetime.date(y, 6, 19)))
    s.add(_observed(datetime.date(y, 7, 4)))
    s.add(_nth_weekday(y, 9, 0, 1))
    s.add(_nth_weekday(y, 11, 3, 4))
    s.add(_observed(datetime.date(y, 12, 25)))
    _HCACHE[y] = s
    return s


def _is_session(d):
    if d.weekday() >= 5:
        return False
    if d in SPECIAL:
        return False
    return d not in _holidays(d.year)


def _next_session_after(d):
    x = d + datetime.timedelta(days=1)
    while not _is_session(x):
        x += datetime.timedelta(days=1)
    return x


def _pages(get, ep, flt):
    rows = []
    page = 1
    while True:
        body = get(BASE + ep, params={"format": "json", "filter": flt, "sort": "record_date",
                                      "page[size]": "10000", "page[number]": str(page)})
        j = json.loads(body)
        data = j["data"]
        rows.extend(data)
        if len(data) < 10000:
            break
        page += 1
        if page > 20:
            raise ValueError("too many pages")
    return rows


def _num(s):
    if s is None:
        return None
    s = str(s).strip().replace(",", "")
    if s == "" or s.lower() == "null":
        return None
    return float(s)


def _series(rows, amt_key):
    out = {}
    for r in rows:
        v = _num(r.get(amt_key))
        if v is None:
            continue
        d = datetime.date.fromisoformat(r["record_date"][:10])
        if d in out:
            raise ValueError("duplicate record date " + str(d))
        out[d] = v
    return out


def fetch(get):
    old_rows = _pages(get, OLD_EP, "tax_deposit_type:eq:" + OLD_TYPE)
    old = _series(old_rows, "tax_deposit_today_amt")
    new_rows = _pages(get, NEW_EP, "transaction_catg:eq:" + NEW_CATG + ",transaction_type:eq:Deposits")
    new = _series(new_rows, "transaction_today_amt")
    if not old or not new:
        raise ValueError("empty source")
    last_old = max(old)

    # The two tables do not overlap in time: the old table ends the day before the new one starts
    # (the 2023-02-14 DTS format change). Level check at the splice, two ways:
    # (1) fiscal-year-to-date continuity: FYTD(new, first record) should equal FYTD(old, last record) + today(new, first)
    # (2) same-season ratio: sum of the first 90 new-table sessions vs the same calendar window one year earlier (old table).
    first_new = min(new)
    fy_old = fy_new = None
    for r in old_rows:
        if r["record_date"][:10] == last_old.isoformat():
            fy_old = _num(r.get("tax_deposit_fytd_amt"))
    for r in new_rows:
        if r["record_date"][:10] == first_new.isoformat():
            fy_new = _num(r.get("transaction_fytd_amt"))
    fy_gap = None
    if fy_old is not None and fy_new is not None and fy_new != 0:
        fy_gap = abs(fy_new - (fy_old + new[first_new])) / abs(fy_new)
    start_new = first_new
    end_new = first_new + datetime.timedelta(days=130)
    s_new = sum(v for d, v in new.items() if start_new <= d <= end_new)
    s_old = sum(v for d, v in old.items() if start_new - datetime.timedelta(days=364) <= d <= end_new - datetime.timedelta(days=364))
    ratio = s_new / s_old if s_old else None
    # Observed when the fetcher was written: FYTD(new) is about 4 % below FYTD(old) + today(new), i.e. the new
    # line is defined slightly narrower than the old one (a level step of about -4 % at the splice, kept as published).
    # The check only guards against a gross break (unit change, wrong line).
    if ratio is None or not (0.85 <= ratio <= 1.35):
        raise ValueError("splice level check failed (same-season ratio)")
    if fy_gap is None or fy_gap > 0.08:
        raise ValueError("splice level check failed (FYTD continuity)")

    # PIT series: old table as first published up to its last record, new table after it
    rec = dict(old)
    for d, v in new.items():
        if d > last_old:
            rec[d] = v
    dates = sorted(rec)
    # publication day of record d = next record date in the data (next federal business day with a DTS);
    # the last record has no known successor and is dropped (never stamped early).
    stamped = {}
    cum = 0.0
    for i, d in enumerate(dates):
        cum += rec[d]
        if i + 1 >= len(dates):
            break
        pub = dates[i + 1]
        if pub <= d:
            continue
        st = _next_session_after(pub)
        # latest record wins on a session; cum includes all records so far
        stamped[st] = (rec[d], cum, (d - EPOCH).days)
    rows = []
    for st in sorted(stamped):
        w, c, rd = stamped[st]
        ds = st.isoformat()
        rows.append((ds, "withheld", float(w)))
        rows.append((ds, "withheld_cum", float(c)))
        rows.append((ds, "record_date", float(rd)))
    return rows
