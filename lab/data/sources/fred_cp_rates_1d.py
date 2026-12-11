import csv
import io

SERIES = ["RIFSPPNA2P2D30NB", "RIFSPPNAAD30NB"]


def fetch(get):
    """FRED fredgraph.csv for the two Fed Board commercial paper rate series (30-day, nonfinancial).

    Returns (YYYY-MM-DD, series id, percent) rows; FRED '.' (missing) days are dropped, not filled.
    """
    rows = []
    for sid in SERIES:
        body = get("https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": sid})
        text = body.decode("utf-8-sig")
        reader = csv.reader(io.StringIO(text))
        header = next(reader)
        if len(header) < 2 or header[1].strip() != sid:
            raise ValueError("unexpected FRED header for " + sid + ": " + ",".join(header))
        seen = set()
        for rec in reader:
            if len(rec) < 2:
                continue
            d = rec[0].strip()
            v = rec[1].strip()
            if not d or v in ("", ".", "NA", "NaN"):
                continue
            d = d[:10]
            if d in seen:
                continue
            seen.add(d)
            rows.append((d, sid, float(v)))
    return rows
