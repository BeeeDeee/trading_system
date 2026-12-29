"""Paths, stages, vaults, registry and loaders of research 28 (prereg §3, §7).

5m grid: row i opens at 2020-01-01 + 5·i minutes; day d = rows 288d .. 288d+287. Loaders return rows [lo, end) of a
block's development period only; holdout rows are never read outside a logged final session.
"""

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from qlab.validation.registry import TrialRegistry
from qlab.validation.vault import Vault, VaultError

ROOT = Path(__file__).resolve().parents[3]
SNAP = "binance_2026-10-03"
DERIVED = ROOT / "data/derived" / SNAP
PANEL5 = DERIVED / "lab_intraday_5m"
R28 = DERIVED / "r28"
DOCS = ROOT / "docs/research28"
REGISTRY = ROOT / "runs/registry/research28.sqlite"
RUNS = ROOT / "runs/research28"
GRID0 = date(2020, 1, 1)
BARS = 288
MAJ = ("BTCUSDT", "ETHUSDT")
M5 = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT")
BLOCK = {**{f: "A" for f in ("FMOM", "ABS", "DIV", "STACK", "BRK", "SLOW", "XS", "SPOT")}, "FLOI": "B", "OBI": "C"}
DEV = {"A": (date(2020, 7, 1), date(2022, 12, 31)), "B": (date(2022, 1, 1), date(2023, 12, 31)),
       "C": (date(2025, 1, 1), date(2026, 9, 30))}
HOLDOUT = {"A": (date(2023, 1, 1), date(2026, 9, 30)), "B": (date(2024, 1, 1), date(2026, 9, 30)),
           "C": (date(2023, 2, 1), date(2024, 12, 31))}
WARM = {"A": GRID0, "B": date(2021, 11, 1), "C": date(2025, 1, 1)}     # first row read for features (dev)

WARM_FINAL = {"A": date(2022, 1, 1), "B": date(2023, 7, 1), "C": date(2022, 10, 1)}
HALF2 = {"A": date(2024, 11, 1), "B": date(2025, 5, 1), "C": date(2024, 1, 1)}      # start of the second half
BOOK_GAPS = {"2023-01", "2023-02"}


def row(d: date) -> int:
    return (d - GRID0).days * BARS


def variants(block: str | None = None) -> list[dict]:
    vs = json.loads((DOCS / "variants.json").read_text())["variants"]
    return [v for v in vs if block is None or BLOCK[v["family"]] == block]


def vault(block: str) -> Vault:
    d = ROOT / "runs/vault_r28" / block
    return Vault(DEV[block][1], d / "frozen.lock", d / "vault.log")


def registry() -> TrialRegistry:
    return TrialRegistry(REGISTRY)


def check_dev(block: str, first: date, last: date) -> None:
    """The development stage of `block` may read `first`..`last` only (block C has its holdout before dev)."""
    if last > DEV[block][1] or (block == "C" and first < DEV["C"][0]):
        raise VaultError(f"block {block}: {first}..{last} is outside the development data")


def members(top: int) -> dict[str, list[str]]:
    m = json.loads((DOCS / "members.json").read_text())["members"]
    return {k: v[:top] for k, v in m.items()}


def bad_months() -> set[tuple[str, str]]:
    return {tuple(x) for x in json.loads((DOCS / "results/data_gate.json").read_text())["bad_symbol_months"]}


def member_rows(sym: str, uni: str, lo: int, end: int) -> np.ndarray:
    """Point-in-time membership per 5m row of [lo, end)."""
    bad = bad_months()
    mem = members(10) if uni == "T10" else None
    fixed = {"MAJ": MAJ, "M5": M5}.get(uni, ())
    out = np.zeros(end - lo, bool)
    for d in range(lo // BARS, -(-end // BARS)):
        m = (GRID0 + timedelta(d)).strftime("%Y-%m")
        ok = (sym in mem.get(m, ())) if mem is not None else sym in fixed
        if ok and (sym, m) not in bad:
            out[max(d * BARS - lo, 0): (d + 1) * BARS - lo] = True
    return out


def load_5m(block: str, uni: str) -> dict[str, dict]:
    """{symbol: columns} for the development period of `block`; `s0` = first row where a signal may fire."""
    check_dev(block, WARM[block], DEV[block][1])
    return _load(uni, WARM[block], *DEV[block], set())


def load_final(block: str, uni: str, methodology: str, commit: str) -> dict[str, dict]:
    """Holdout of `block` with its warm-up; only inside the one logged final session."""
    vault(block).check_final_session(methodology, SNAP, commit)
    return _load(uni, WARM_FINAL[block], *HOLDOUT[block], BOOK_GAPS if block == "C" else set())


def _load(uni: str, warm: date, first: date, last: date, skip: set[str]) -> dict[str, dict]:
    lo, end = row(warm), row(last + timedelta(1))
    syms = json.loads((PANEL5 / "meta.json").read_text())["symbols"]
    mm = {k: np.load(PANEL5 / f"{k}.npy", mmap_mode="r") for k in ("o", "h", "l", "c", "qv", "tbq", "funding", "real")}
    want = {"MAJ": MAJ, "M5": M5}.get(uni) or tuple(sorted({s for m, v in members(10).items() for s in v
                                                            if first.strftime("%Y-%m") <= m <= last.strftime("%Y-%m")}))
    out = {}
    for s in want:
        j = syms.index(s)
        d = {k: np.array(mm[k][lo:end, j], dtype=bool if k == "real" else np.float64) for k in mm}
        d["member"] = member_rows(s, uni, lo, end)
        for m in skip:                                      # months without enough book data (prereg §3)
            a = date(int(m[:4]), int(m[5:]), 1)
            d["member"][max(row(a) - lo, 0):max(row((a + timedelta(32)).replace(day=1)) - lo, 0)] = False
        if not d["member"].any() or not d["real"].any():
            continue
        f = np.flatnonzero(d["real"])[0]
        for k in ("o", "h", "l", "c"):
            d[k][:f] = np.nan
        for k in ("qv", "tbq", "funding"):
            d[k] = np.nan_to_num(d[k])
        d |= {"lo": lo, "s0": row(first) - lo}
        out[s] = d
    return out


def attach(block: str, data: dict, kind: str) -> None:
    """Add spot / open interest / book columns (built by r28_build.py on the full 5m grid) to the 5m data."""
    for s, d in data.items():
        a = np.load(R28 / f"{kind}_{s}.npy", mmap_mode="r")
        lo, n = d["lo"], len(d["c"])
        names = {"spot": ("sqv", "stbq"), "oi": ("oi",), "book": ("b1", "b2", "dep1")}[kind]
        for i, k in enumerate(names):
            d[k] = np.array(a[lo:lo + n, i], dtype=np.float64)
