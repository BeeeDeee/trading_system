"""Agent definitions (`lab/agents/agents.yaml`) and the framework context copied into their workspaces.

The definition is framework data: model, prompt file, tools, allowed `lab` verbs, timeout, and the context
items an agent gets. Context items are produced here, never by an agent.
"""

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import yaml

from lab.framework import factsheets
from lab.framework.blackboard import card_families
from lab.framework.paths import LAB_DIR, LabPaths

AGENTS_DIR = LAB_DIR / "agents"
EXAMPLE_CARD = LAB_DIR / "examples" / "etf_sector_momentum.yaml"


@dataclass(frozen=True)
class AgentSpec:
    name: str
    model: str
    prompt_file: Path
    tools: tuple[str, ...]
    lab_verbs: tuple[str, ...]
    timeout_s: float
    effort: str | None
    context: tuple[str, ...]

    @property
    def prompt(self) -> str:
        return self.prompt_file.read_text()


def spec(agent: str, config: Path = AGENTS_DIR / "agents.yaml") -> AgentSpec:
    cfg = yaml.safe_load(config.read_text())
    if agent not in cfg["agents"]:
        raise KeyError(f"no headless definition for agent {agent!r} in {config.name}")
    a = {**cfg["defaults"], **cfg["agents"][agent]}
    return AgentSpec(agent, a["model"], config.parent / a["prompt"], tuple(a["tools"]), tuple(a["lab_verbs"]),
                     float(a["timeout_s"]), a.get("effort"), tuple(a.get("context", ())))


def context_items(agent: str) -> tuple[str, ...]:
    try:
        return spec(agent).context
    except KeyError:
        return ()   # agents without a headless definition yet (stubs) get no extra context


def render_context(lab, ws: Path, items: tuple[str, ...], hid: str | None = None) -> None:
    paths: LabPaths = lab.paths
    for item in items:
        match item:
            case "factsheets":
                try:
                    shutil.copy(factsheets.get(paths.home, paths.catalog), ws / "factsheets.md")
                except (OSError, KeyError, ValueError) as e:   # no data on this machine (tests, CI)
                    (ws / "factsheets.md").write_text(f"# Fact sheets unavailable\n\n{type(e).__name__}: {e}\n")
            case "prior_studies":
                shutil.copy(AGENTS_DIR / "context" / "prior_studies.md", ws / "prior_studies.md")
            case "card_schema":
                shutil.copy(LAB_DIR / "framework" / "schemas" / "hypothesis.schema.json", ws / "hypothesis.schema.json")
            case "card_example":
                shutil.copy(EXAMPLE_CARD, ws / "card_example.yaml")
            case "card_example_ml":
                shutil.copy(LAB_DIR / "examples" / "ml_stock_gbm.yaml", ws / "card_example_ml.yaml")
            case "gates":
                shutil.copy(paths.gates, ws / "gates.yaml")
            case "history":
                if hid:
                    (ws / "history.json").write_text(json.dumps(history(lab, hid), indent=2, ensure_ascii=False))
            case "lessons":
                from lab.framework import lessons
                f = lessons.path(lab)
                (ws / "lessons.md").write_text(f.read_text() if f.exists() else "# Lessons\n\nNone yet.\n")
            case "knowledge":
                from lab.framework import knowledge
                f = knowledge.path(lab)
                (ws / "knowledge.md").write_text(f.read_text() if f.exists() else "# Lab knowledge base\n\nEmpty.\n")
            case "cases":
                (ws / "cases.json").write_text(json.dumps(cases(lab), indent=2, ensure_ascii=False, default=str))
            case "paper":
                (ws / "paper.json").write_text(json.dumps(paper_summary(lab), indent=2, ensure_ascii=False))
            case "families":
                (ws / "families.json").write_text(json.dumps(families(lab), indent=2, ensure_ascii=False))
            case "blocked":
                (ws / "blocked.json").write_text(json.dumps(blocked(lab), indent=2, ensure_ascii=False))
            case "family":
                if hid:
                    (ws / "family.json").write_text(json.dumps(family(lab, hid), indent=2, ensure_ascii=False))
            case _:
                raise ValueError(f"unknown context item {item!r}")


def history(lab, hid: str) -> dict:
    """Everything said and done about one hypothesis, with full payloads (IMPL_DONE summaries, earlier
    objections and verdicts, gate results) and the transitions, in time order."""
    msgs = [{"id": r["id"], "ts": r["created_at"], "type": r["type"], "from": r["from_agent"], "to": r["to_agent"],
             "payload": json.loads(r["payload_json"])}
            for r in lab.con.execute("SELECT * FROM messages WHERE hypothesis_id = ? ORDER BY id", (hid,))]
    trans = [{"ts": r["ts"], "version": r["version"], "from": r["from_status"], "to": r["to_status"],
              "actor": r["actor"], "reason": r["reason"]}
             for r in lab.con.execute("SELECT * FROM transitions WHERE hypothesis_id = ? ORDER BY id", (hid,))]
    h = lab.hypothesis(hid)
    return {"hypothesis_id": hid, "version": h["version"], "status": h["status"],
            "objection_rounds": h["objection_rounds"], "messages": msgs, "transitions": trans}


def family(lab, hid: str) -> dict:
    """The multiple-testing context: every hypothesis and every recorded trial of the same family."""
    card = lab.card(hid)
    fam, fams = card["family"], card_families(card)
    members = sorted({m for f in fams for m in lab.family_members(f)})
    hyps = [{"id": r["id"], "title": r["title"], "family": r["family"], "status": r["status"],
             "reject_stage": r["reject_stage"], "reject_code": r["reject_code"]}
            for r in lab.hypotheses() if r["family"] in members]
    return {"family": fam, "canonical": lab.canonical_family(fam), "related_families": fams[1:],
            "merged_names": members, "trials_recorded": lab.family_trials(fams), "hypotheses": hyps,
            **({"trials_with_all_wild_cards": lab.family_trials(fams, wild=True)} if lab.carries_wild_pool(card) else {})}


def families(lab) -> list[dict]:
    """The Chair's view: every canonical family with its names, hypotheses, trials and holdout attempts."""
    out = {}
    for h in lab.hypotheses():
        root = lab.canonical_family(h["family"])
        f = out.setdefault(root, {"family": root, "merged_names": lab.family_members(root),
                                  "trials": lab.family_trials(root),
                                  "holdout_attempts": lab.family_holdout_attempts(root), "hypotheses": []})
        f["hypotheses"].append({"id": h["id"], "title": h["title"], "family": h["family"], "status": h["status"],
                                "reject_stage": h["reject_stage"], "reject_code": h["reject_code"],
                                "updated_at": h["updated_at"]})
    return list(out.values())


def blocked(lab) -> list[dict]:
    """Hypotheses waiting for data, with what they need (the Archivist's brief)."""
    out = []
    for h in lab.hypotheses("BLOCKED_DATA"):
        card = lab.card(h["id"])
        out.append({"id": h["id"], "title": card["title"], "asset_classes": card.get("asset_classes"),
                    "signal": card.get("signal", {}).get("description"),
                    "data_requirements": card.get("data_requirements")})
    return out


def cases(lab) -> list[dict]:
    """The Librarian's brief: every hypothesis that is decided (or past G3) and has no accepted lesson for its
    current version yet, with card, gate metrics, the Builder's summary and the transitions."""
    from lab.framework import lessons
    done = {(r["hypothesis_id"]) for r in lab.con.execute(
        "SELECT l.hypothesis_id FROM lessons l JOIN messages m ON m.id = l.message_id "
        "JOIN hypotheses h ON h.id = l.hypothesis_id WHERE l.ts >= h.updated_at")}
    out = []
    for h in lab.hypotheses():
        if h["id"] in done or h["status"] not in {str(s) for s in lessons.LESSON_STATES}:
            continue
        hist = history(lab, h["id"])
        gates = [{"gate": r["gate"], "version": r["version"], "passed": bool(r["passed"]),
                  "reason_code": r["reason_code"], "metrics": json.loads(r["metrics_json"])}
                 for r in lab.con.execute("SELECT * FROM gate_results WHERE hypothesis_id = ? ORDER BY id",
                                          (h["id"],))]
        out.append({"id": h["id"], "status": h["status"], "reject_stage": h["reject_stage"],
                    "reject_code": h["reject_code"], "card": lab.card(h["id"]), "gate_results": gates,
                    "builder_summaries": [m["payload"].get("summary") for m in hist["messages"]
                                          if m["type"] == "IMPL_DONE"],
                    "skeptic": [m["payload"] for m in hist["messages"] if m["from"] == "skeptic"],
                    "transitions": hist["transitions"]})
    return out


def paper_summary(lab) -> list[dict]:
    """The Steward's brief: every hypothesis that is or was paper trading, with its forward record."""
    import numpy as np

    from lab.framework import metrics, paper
    out = []
    for h in lab.hypotheses():
        rec = paper.record(lab, h["id"])
        if not rec["days"]:
            continue
        ex, bx = rec["ret"] - rec["cash"], rec["bench"] - rec["cash"]
        last30 = slice(max(0, rec["days"] - 30), rec["days"])
        out.append({"id": h["id"], "title": h["title"], "status": h["status"], "days": rec["days"],
                    "first": rec["first"], "last": rec["last"], "entries": rec["entries"],
                    "cum_return": float(np.prod(1 + rec["ret"]) - 1), "bench_cum_return": float(np.prod(1 + rec["bench"]) - 1),
                    "sharpe": metrics.sharpe(ex, 365.0), "bench_sharpe": metrics.sharpe(bx, 365.0),
                    "max_dd": rec["max_dd"], "dev_max_dd": paper.dev_max_dd(lab, h["id"]),
                    "last_30_days_return": float(np.prod(1 + rec["ret"][last30]) - 1),
                    "g5_ready": paper.ready(lab, h["id"]) if h["status"] == "PAPER" else None})
    return out
