import re
import io
import zipfile
import datetime

PAGE = "https://www.worldbank.org/en/research/commodity-markets"
LINK_RE = r'https?://[^"\'\s<>]*CMO-Historical-Data-Monthly\.xlsx'
KEYS = {"Gold": "GOLD", "Platinum": "PLATINUM"}
MONTHS = {"January": 1, "February": 2, "March": 3, "April": 4, "May": 5, "June": 6, "July": 7,
          "August": 8, "September": 9, "October": 10, "November": 11, "December": 12}

# special full-day closures of the NYSE that can fall on a first session of a month (plus a few others)
SPECIAL = {
    datetime.date(2001, 9, 11), datetime.date(2001, 9, 12), datetime.date(2001, 9, 13),
    datetime.date(2001, 9, 14), datetime.date(2004, 6, 11), datetime.date(2007, 1, 2),
    datetime.date(2012, 10, 29), datetime.date(2012, 10, 30), datetime.date(2018, 12, 5),
    datetime.date(2025, 1, 9),
}


def easter(y):
    a = y % 19
    b, c = divmod(y, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = (h + l - 7 * m + 114) % 31 + 1
    return datetime.date(y, month, day)


def is_session(d):
    if d.weekday() >= 5:
        return False
    if d in SPECIAL:
        return False
    if d.month == 1 and d.day == 1:
        return False
    if d.month == 1 and d.day == 2 and d.weekday() == 0:  # Jan 1 on a Sunday: observed Monday
        return False
    if d == easter(d.year) - datetime.timedelta(days=2):  # Good Friday
        return False
    if d.month == 9 and d.weekday() == 0 and d.day <= 7:  # Labor Day
        return False
    return True


def first_session(y, m):
    d = datetime.date(y, m, 1)
    while not is_session(d):
        d += datetime.timedelta(days=1)
    return d


def stamp_for(y, m):
    m2 = m + 2
    y2 = y
    if m2 > 12:
        m2 -= 12
        y2 += 1
    return first_session(y2, m2)


def parse_workbook(x):
    z = zipfile.ZipFile(io.BytesIO(x))
    ss = z.read("xl/sharedStrings.xml").decode("utf-8", "replace")
    strs = []
    for it in re.findall(r"<si[^>]*>(.*?)</si>", ss, re.S):
        s = "".join(re.findall(r"<t[^>]*>(.*?)</t>", it, re.S))
        s = s.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
        strs.append(s)
    wb = z.read("xl/workbook.xml").decode("utf-8", "replace")
    rels = z.read("xl/_rels/workbook.xml.rels").decode("utf-8", "replace")
    rid = None
    for tag in re.findall(r"<sheet [^>]*>", wb):
        if 'name="Monthly Prices"' in tag:
            rid = re.search(r'r:id="([^"]*)"', tag).group(1)
    if rid is None:
        raise ValueError("sheet Monthly Prices not found")
    target = None
    for tag in re.findall(r"<Relationship [^>]*>", rels):
        if 'Id="%s"' % rid in tag:
            target = re.search(r'Target="([^"]*)"', tag).group(1)
    if target is None:
        raise ValueError("sheet target not found")
    path = "xl/" + target if not target.startswith("/") else target[1:]
    sh = z.read(path).decode("utf-8", "replace")
    cells = {}
    for col, rn, attrs, inner in re.findall(r'<c r="([A-Z]+)(\d+)"([^>]*?)(?:/>|>(.*?)</c>)', sh, re.S):
        m = re.search(r't="(\w+)"', attrs)
        t = m.group(1) if m else "n"
        v = re.search(r"<v>(.*?)</v>", inner or "")
        if v is None:
            continue
        val = v.group(1)
        if t == "s":
            val = strs[int(val)]
            t = "str"
        cells[(col, int(rn))] = (t, val)
    return cells


def fetch(get):
    """World Bank Commodity Price Data (Pink Sheet), monthly historical file: Gold and Platinum, USD per troy oz."""
    page = get(PAGE).decode("utf-8", "replace")
    links = re.findall(LINK_RE, page)
    if not links:
        raise ValueError("Pink Sheet monthly file link not found on the World Bank page")
    cells = parse_workbook(get(links[0]))

    # header row: the row where the strings "Gold" and "Platinum" appear as column names
    cols = {}
    hdr_row = None
    for (col, rn), (t, val) in cells.items():
        if t == "str" and val.strip() in KEYS and rn < 12:
            cols[KEYS[val.strip()]] = col
            hdr_row = rn
    if set(cols) != set(KEYS.values()):
        raise ValueError("Gold/Platinum columns not found: %r" % (cols,))
    # units row right below the header must be USD per troy ounce
    for key, col in cols.items():
        unit = cells.get((col, hdr_row + 1), ("", ""))[1]
        if "troy" not in unit:
            raise ValueError("unexpected unit for %s: %r" % (key, unit))

    # date the file was last updated ("Updated on December 02, 2026"): rows stamped after it are not yet knowable
    upd = None
    for (col, rn), (t, val) in cells.items():
        if t == "str" and rn < 6:
            m = re.match(r"Updated on ([A-Za-z]+) (\d{1,2}), (\d{4})", val.strip())
            if m and m.group(1) in MONTHS:
                upd = datetime.date(int(m.group(3)), MONTHS[m.group(1)], int(m.group(2)))
    if upd is None:
        raise ValueError("update date of the file not found")

    rows = []
    seen = set()
    for (col, rn), (t, val) in sorted(cells.items(), key=lambda kv: kv[0][1]):
        if col != "A" or t != "str" or rn <= hdr_row + 1:
            continue
        m = re.match(r"^(\d{4})M(\d{2})$", val.strip())
        if not m:
            continue
        y, mo = int(m.group(1)), int(m.group(2))
        if not 1 <= mo <= 12:
            continue
        stamp = stamp_for(y, mo)
        if stamp > upd:
            continue
        for key, c in cols.items():
            cell = cells.get((c, rn))
            if cell is None or cell[0] != "n":
                continue
            try:
                x = float(cell[1])
            except ValueError:
                continue
            if x <= 0:
                continue
            k = (stamp, key)
            if k in seen:
                continue
            seen.add(k)
            rows.append((stamp.isoformat(), key, x))
    rows.sort()
    return rows
