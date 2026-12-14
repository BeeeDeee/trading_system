import json

BASE = "https://community-api.coinmetrics.io/v4"
METRIC = "CapMVRVCur"

# Ambiguous or reused tickers, dropped as in coinmetrics_supply_1d / coinmetrics_adractcnt_1d.
DROP = {"LUNA", "LUNA2", "LUNC", "UST", "USTC", "REP", "REPV2", "BCC", "ANT", "MIR", "BNB",
        "AVAXC", "AVAXP", "AVAXX"}

# Fallback if the catalog cannot be parsed (assets the hypothesis names).
FALLBACK = ["btc", "eth", "ltc", "bch", "xrp", "ada", "doge", "link", "etc", "xlm", "dash", "zec",
            "bat", "zrx", "mkr", "mana", "snx", "uni", "aave", "comp", "crv", "yfi", "sushi",
            "1inch", "algo", "xtz", "neo", "omg", "knc"]


def _catalog_assets(get):
    """Asset ids that the community tier serves for the metric (any catalog layout)."""
    found = []
    for path in ("/catalog-v2/asset-metrics", "/catalog/asset-metrics"):
        try:
            body = get(BASE + path, params={"metrics": METRIC})
            doc = json.loads(body)
        except Exception:
            continue
        stack = [doc]
        while stack:
            node = stack.pop()
            if isinstance(node, dict):
                for k, v in node.items():
                    if k == "assets" and isinstance(v, list):
                        for a in v:
                            if isinstance(a, str):
                                found.append(a)
                    elif k == "asset" and isinstance(v, str):
                        found.append(v)
                    elif isinstance(v, (dict, list)):
                        stack.append(v)
            elif isinstance(node, list):
                for v in node:
                    if isinstance(v, (dict, list)):
                        stack.append(v)
        if found:
            break
    out = []
    seen = set()
    for a in found:
        a = a.strip().lower()
        if a and a not in seen:
            seen.add(a)
            out.append(a)
    return out


def fetch(get):
    assets = _catalog_assets(get)
    if not assets:
        assets = list(FALLBACK)
    assets = [a for a in assets if a.upper() not in DROP]
    rows = {}
    chunk = 20
    for i in range(0, len(assets), chunk):
        part = assets[i:i + chunk]
        url = BASE + "/timeseries/asset-metrics"
        params = {
            "assets": ",".join(part),
            "metrics": METRIC,
            "frequency": "1d",
            "start_time": "2009-01-01",
            "page_size": "10000",
            "paging_from": "start",
            "null_as_zero": "false",
        }
        pages = 0
        while url and pages < 60:
            body = get(url, params=params)
            doc = json.loads(body)
            for item in doc.get("data", []):
                v = item.get(METRIC)
                if v is None or v == "":
                    continue
                try:
                    val = float(v)
                except (TypeError, ValueError):
                    continue
                if val != val:
                    continue
                key = str(item["asset"]).upper() + "USDT.P"
                rows[(str(item["time"])[:10], key)] = val
            url = doc.get("next_page_url")
            params = None
            pages += 1
    return [(d, k, v) for (d, k), v in sorted(rows.items())]
