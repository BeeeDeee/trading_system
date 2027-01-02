"""Scout briefs: steer each `propose` run toward the least explored horizon and asset group.

Left alone, the Scout converges on the cheapest instruments and one horizon (four of its first five cards were
SPY/IEF or monthly switches). The brief is chosen deterministically from the registry: the (horizon, asset
group) cell with the fewest hypotheses, ties broken in a fixed order, and a multi-timeframe requirement while
fewer than half of the cards combine timeframes. It is a direction for diversity, not a quality waiver.
"""

import json
import re
from pathlib import Path

import yaml

from lab.framework import catalog
from lab.framework.blackboard import Lab

HORIZONS = (("scalp", "minutes to a day (5m / 15m candles)", 0, 1), ("short", "1-5 trading days", 1, 5), ("swing", "1-4 weeks", 5, 25),
            ("medium", "1-6 months", 25, 130), ("long", "6-24 months", 130, 10**6))
GROUPS = {"crypto": "crypto (Binance spot or perpetuals, optionally the hourly-derived daily features)",
          "us_equity": "US single stocks, cross-sectional (sharadar_sep, liq_n or sp500)",
          "us_etf": "US ETFs across asset classes (sharadar_sfp)",
          "cross_asset": "cross-asset (signals from one market, trades in another; FRED macro series allowed)"}


def horizon(card: dict) -> str:
    days = float((card.get("holding_period") or {}).get("typical_days") or 0)
    return next(h for h, _, lo, hi in HORIZONS if lo <= days < hi)


def group(card: dict) -> str:
    classes = set(card.get("asset_classes") or [])
    if len(classes) > 1 or "macro" in classes:
        return "cross_asset"
    if classes & {"crypto_spot", "crypto_perp"}:
        return "crypto"
    return "us_equity" if "us_equity" in classes else "us_etf"


def multi_timeframe(card: dict) -> bool:
    return len(set((card.get("signal") or {}).get("timeframes") or [])) >= 2


def is_ml(card: dict) -> bool:
    return bool(card.get("ml"))


ML_SHARE = 0.25     # the Scout is asked for a learned-model card while fewer than this share of the cards have one
ML_TEXT = (
    " Make it a LEARNED-MODEL card (`ml` block): the signal is the output of a walk-forward model trained inside "
    "`lab.framework.ml.walk_forward` (ridge, logit, rf = random forest, gbm = LightGBM, mlp, or lstm / tcn on the last "
    "seq_len days of the feature vectors), not a hand-written rule. Cross-sectional scoring of US stocks or crypto pairs "
    "is where there is enough data; a model with 2-3 instruments learns nothing. The card needs a feature list with "
    "a reason for each feature, a label horizon that matches the holding period, a refit schedule, and `why_not_linear`: "
    "the interaction, nonlinearity or temporal pattern a ridge on the same features would miss, and who pays for it. "
    "Small models and few features beat large ones here; the judge's default for 'the network found something' is "
    "overfitting. Read the ML section of the instructions before writing the card.")


def choose(lab: Lab, scalp: bool = True) -> dict:
    import json
    cards = [json.loads(h["card_json"]) for h in lab.hypotheses()]
    counts = {(h, g): 0 for h, *_ in HORIZONS for g in GROUPS if h != "scalp" or g == "crypto"}   # scalping: crypto only
    for c in cards:
        counts[(horizon(c), group(c))] += 1
    if not scalp:                                  # wild cards need a mechanism_test, which the intraday judge has not
        counts.pop(("scalp", "crypto"))
    # the scalping cell counts double (owner, 2026-10-13): it is proposed about twice as often as any other cell
    (h, g), _ = min(counts.items(), key=lambda kv: kv[1] / (SCALP_WEIGHT if kv[0][0] == "scalp" else 1.0))   # dict order breaks ties
    mtf = sum(map(multi_timeframe, cards)) < len(cards) / 2
    ml = h != "scalp" and sum(map(is_ml, cards)) < ML_SHARE * max(len(cards), 1)   # scalping has no ml contract
    return {"horizon": h, "group": g, "multi_timeframe": mtf, "ml": ml}


SCALP_WEIGHT = 2.0
SCALP_TEXT = (
    "propose. Brief for this run (diversity of the lab's portfolio of ideas): SCALPING. A signal on 5m or 15m candles "
    "of Binance USD-M perpetuals (dataset binance_perp_15m; use '5m' only if the card truly needs it, 5m data may not "
    "exist yet), holding a few candles to a few hours. Fields: o h l c, quote volume, number of trades, taker-buy "
    "volume, funding. Universe: crypto_top_n (n 5-30) or a short instrument list; long and short allowed. List the "
    "timeframe ('15m') in signal.timeframes, put typical_days below 1 in holding_period, and do NOT declare a "
    "mechanism_test (the intraday judge has none). Think about who pays you: forced liquidations, funding "
    "settlement, session opens, order-flow imbalance (taker-buy share), range compression and expansion. A scalp "
    "pays two taker fees plus slippage per trade (at least 13 bps round trip even for BTC), so rare, high-"
    "conviction entries survive and frequent small ones do not.")


def text(brief: dict) -> str:
    if brief["horizon"] == "scalp":
        return SCALP_TEXT + (" The brief is a direction, not a waiver: if no idea with a real mechanism fits it, take "
                             "the closest fit and say why in notes.")
    span = next(s for h, s, *_ in HORIZONS if h == brief["horizon"])
    out = (f"propose. Brief for this run (diversity of the lab's portfolio of ideas): holding horizon "
           f"{brief['horizon']} ({span}); asset group: {GROUPS[brief['group']]}.")
    if brief["multi_timeframe"]:
        out += (" Combine timeframes: a signal on one timeframe confirmed or filtered by another (e.g. a slow "
                "weekly/monthly regime confirming a faster daily entry, or hourly-derived features gating a "
                "daily signal); list them in signal.timeframes.")
    if brief.get("ml"):
        out += ML_TEXT
    out += " Declare a mechanism_test (event + primary horizon) so the judge tests the mechanism before the strategy."
    return out + (" The brief is a direction, not a waiver: if no idea with a real mechanism fits it, take the "
                  "closest fit and say why in notes.")


# Owner queue (owner, 2026-11-10): ideas the owner wants tested go first, one per Scout `propose` run, before the
# diversity brief. An entry is consumed once a card cites it with `owner_seed: <id>` in its notes; `skip: true`
# takes an entry out by hand, `needs_dataset: <id>` holds it until the catalog has that dataset. The Scout still writes
# the whole card (mechanism, forecasts, falsification).
OWNER_QUEUE = Path(__file__).resolve().parents[1] / "briefs" / "owner_queue.yaml"
SEED_RE = re.compile(r"owner_seed:\s*([A-Za-z0-9_-]+)")


def owner_seed(lab: Lab, path: Path | None = None) -> dict | None:
    """The first queue entry that no card cites yet, or None."""
    path = path or OWNER_QUEUE
    if not path.exists():
        return None
    seeds = yaml.safe_load(path.read_text()) or []
    done = {m for h in lab.hypotheses() for m in SEED_RE.findall(json.loads(h["card_json"]).get("notes") or "")}
    have = set(catalog.load(lab.paths.catalog)) if any(s.get("needs_dataset") for s in seeds) else set()
    return next((s for s in seeds if s["id"] not in done and not s.get("skip")
                 and (not s.get("needs_dataset") or s["needs_dataset"] in have)), None)


def seed_families(card: dict, path: Path | None = None) -> list[str]:
    """The families the queue entries a card cites tell it to carry (`families:` of the entry; the first one is
    the card's own family, the others its related_families). Empty for a card without such an entry."""
    path = path or OWNER_QUEUE
    ids = SEED_RE.findall(card.get("notes") or "")
    if not ids or not path.exists():
        return []
    seeds = {s["id"]: s for s in yaml.safe_load(path.read_text()) or []}
    return [f for i in ids for f in seeds.get(i, {}).get("families", [])]


def queue(path: Path | None = None) -> list[dict]:
    path = path or OWNER_QUEUE
    return (yaml.safe_load(path.read_text()) or []) if path.exists() else []


def cites_queue(card: dict) -> bool:
    """True when the card carries out an entry that really is in the owner's queue."""
    return bool(set(SEED_RE.findall(card.get("notes") or "")) & {s["id"] for s in queue()})


def _budget(lab: Lab, key: str):
    f = lab.paths.lab / "budget.yaml"
    return (yaml.safe_load(f.read_text()) or {}).get(key) if f.exists() else None


# Wild cards (owner, 2027-01-02): a share of the proposals leaves the literature. The gates are the same; only the
# idea, not its rules, is meant to be unusual. A card carries WILD_MARK in its notes so the two kinds can be compared.
WILD_MARK = "idea_mode: wild"
WILD_COST_MARGIN = 3


def is_wild(card: dict) -> bool:
    return WILD_MARK in (card.get("notes") or "")


def wild_turn(lab: Lab) -> bool:
    """Spreads `wild_share` evenly over the numbered hypotheses (0.4 = two of every five). Stateless: a run that sends
    no card leaves the count, so the same kind is asked for again."""
    pct = round(100 * float(_budget(lab, "wild_share") or 0))
    n = len(lab.hypotheses())
    return (n + 1) * pct // 100 > n * pct // 100


def wild_problems(card: dict) -> list[str]:
    """What a card marked wild must satisfy before it is sent (`lab check`, `lab send`)."""
    if not is_wild(card):
        return []
    out = []
    if card.get("references"):
        out.append("wild card: it cites literature on its effect, so it is not a wild idea. Keep the citation and take a "
                   "different idea for this run; never delete a reference to pass this check")
    if not card.get("mechanism_test"):
        out.append("wild card: mechanism_test is required (one event, one primary horizon)")
    if not str((card.get("mechanism") or {}).get("counterparty") or "").strip():
        out.append("wild card: mechanism.counterparty is required (who pays, and why they keep doing it)")
    return out


def wild_text(group_: str) -> str:
    return (
        "propose. Brief for this run: a WILD card. Leave the literature: no published anomaly, no textbook factor, no "
        "variant or mirror of a card in registry.json or a study in prior_studies.md. Be unusual in the MECHANISM, "
        "not in the rules: a random combination of indicators or filters is noise mining and worth nothing. Look "
        "where few people look: flows somebody is forced to make (mandates, margin, tax, settlement, "
        "index and fund mechanics, token unlocks, collateral), plumbing and calendar quirks of a market (holidays in one "
        "venue and not in another, fixing and roll times, rule changes that recur), behaviour of a specific group of "
        "participants, or a link between two markets or datasets nobody would put side by side. First list five "
        "candidate ideas for yourself, drop the ones you have read about, and send the one whose payer is clearest. "
        f"Preferred asset group: {GROUPS[group_]}; take another if the idea lives there. Any holding period from 1 to 60 "
        f"days. Requirements: write `{WILD_MARK}` as the first line of notes; name who loses money, why they "
        "must or keep doing it, and why it is not arbitraged away; exactly one event and one primary "
        "horizon in mechanism_test; an expected gross effect per event of at least "
        f"{WILD_COST_MARGIN} times the round-trip cost, with the arithmetic in notes; at most two parameters. No "
        "references: if you know or find a paper on the effect, the idea is not wild, take another one (never hide "
        "a reference). You may use a search to check that it is not published. The gates are exactly the same as for any "
        "card. Say in notes what result would show that the mechanism is wrong.")


# Closed families (owner, 2027-01-02): three families held about 40 % of the first 375 hypotheses. A canonical family
# with `max_tested_per_family` (budget.yaml) hypotheses tested at G1 takes no new Scout cards.
def closed_families(lab: Lab) -> list[dict]:
    cap = _budget(lab, "max_tested_per_family")
    if not cap:
        return []
    tested: dict[str, int] = {}
    for r in lab.con.execute("SELECT h.family, COUNT(DISTINCT h.id) FROM hypotheses h JOIN gate_results g "
                             "ON g.hypothesis_id = h.id WHERE g.gate = 'G1' GROUP BY h.family"):
        root = lab.canonical_family(r[0])
        tested[root] = tested.get(root, 0) + r[1]
    return [{"family": f, "tested": n, "names": lab.family_members(f)}
            for f, n in sorted(tested.items(), key=lambda x: (-x[1], x[0])) if n >= int(cap)]


def closed_problem(card: dict, closed: list[dict]) -> str | None:
    for c in closed:
        if card.get("family") in c["names"]:
            return (f"family {card['family']!r} is closed: {c['tested']} hypotheses of {c['family']!r} were tested already. "
                    "Propose a different mechanism; the same one under a new name will be merged back")
    return None


def closed_text(closed: list[dict]) -> str:
    if not closed:
        return ""
    return (" Closed families, no new cards (the mechanism is mined out, a new name for it does not help): "
            + ", ".join(c["family"] for c in closed) + "; their merged names are in closed_families.json.")


def seed_text(seed: dict) -> str:
    return (f"propose. OWNER QUEUE item {seed['id']} ({seed['title']}): the owner asked for this idea to be tested. "
            f"Turn it into one full card. Write `owner_seed: {seed['id']}` as the first line of notes (this marks the "
            "queue item done). You own the details: mechanism, counterparty, exact rules, grids, forecasts and "
            "falsification criteria, within the lab's data and contracts. If the data the idea needs is not in the "
            "catalog, still write the card (it will wait in BLOCKED_DATA) and say what is missing in notes. If the "
            "idea is a duplicate or cannot be made honest, write the closest honest card and explain why in notes. "
            + (f"Binding: family {seed['families'][0]!r}" + (f", related_families {seed['families'][1:]}"
               if len(seed["families"]) > 1 else "") + " (the tick refuses a card without them). "
               if seed.get("families") else "")
            + "Owner's description:\n" + seed["text"].strip())


def next_task(lab: Lab, path: Path | None = None) -> str:
    """The Scout's propose task: the owner's queue first, then the diversity brief."""
    seed = owner_seed(lab, path)
    if seed:
        return seed_text(seed)
    task = wild_text(choose(lab, scalp=False)["group"]) if wild_turn(lab) else text(choose(lab))
    return task + closed_text(closed_families(lab))
