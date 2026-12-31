"""SSQ pregame write-ups and three-leg selections, isolated from unit accounting."""
from datetime import datetime, timezone
import json
import sys
from pathlib import Path

from ssq_store import ROOT, SCHEMA, CT, check_lock, check_starts, dump, replay


def check_report(doc, day, published=None):
    check_lock(doc, day, published)
    refs = {t["id"]: t for t in doc["tickets"]}
    for t in refs.values():
        if len(t["legs"]) != 1 or not all(type(k) is int and 0 <= k <= n
                                         for k, n in zip(t["hits"], (5, 10, 20))) or len(t["hits"]) != 3:
            raise ValueError("Invalid prop reference")
        a, b, c = t["hits"]
        if not (0 <= b - a <= 5 and 0 <= c - b <= 10):
            raise ValueError("Inconsistent form counts")
    if len(set(doc["top"])) != len(doc["top"]) or not set(doc["top"]) <= refs.keys():
        raise ValueError("Unknown or duplicate prop")
    seen = set()
    for slip in doc["combos"]:
        ids = tuple(sorted(slip["refs"]))
        if len(set(ids)) != 3 or len(ids) != 3 or ids in seen:
            raise ValueError("Duplicate or missing combo leg")
        seen.add(ids)
        legs = [refs[k] for k in ids]
        if len({t["book"] for t in legs}) != 1:
            raise ValueError("Use one book for all legs")
        count = len({t["legs"][0]["game_id"] for t in legs})
        if {"SGP": 1, "SGP+": 2, "Parlay": 3}.get(slip["kind"]) != count:
            raise ValueError("Matchups do not match ticket type")
    return doc


def freeze_report(draft, root=ROOT):
    check_starts(draft["tickets"], datetime.now(CT).date().isoformat())
    now = datetime.now(timezone.utc).replace(microsecond=0)
    day = now.astimezone(CT).date().isoformat()
    stamp = now.isoformat().replace("+00:00", "Z")
    # The leg market prices are reference quotes. No combined odds are inferred.
    doc = dict(draft, schema=SCHEMA, date=day, locked_utc=stamp,
               tickets=[dict(t, date=day, locked_utc=stamp, category="Single") for t in draft["tickets"]])
    check_report(doc, day)
    path = root / "reports" / f"{day}.json"
    payload = dump(doc)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(payload)
    return path


def reports(root=ROOT):
    return {p.stem: check_report(json.loads(p.read_text(encoding="utf-8")), p.stem)
            for p in (root / "reports").glob("*.json")}


def evaluate(doc, entry=None):
    day = doc["date"]
    check_report(doc, day, entry["published_utc"] if entry else None)
    state = {"schema": SCHEMA, "slates": {day: entry} if entry else {}}
    graded, _ = replay(state, {day: doc})
    refs = {t["id"]: {k: t[k] for k in ("status", "be_pct", "leg_results")} for t in graded}
    outcomes = {}
    tickets = {t["id"]: t for t in doc["tickets"]}
    for s in doc["combos"]:
        states = {refs[k]["status"] for k in s["refs"]}
        # BetMGM NHL SGPs are repriced on surviving legs. These reports
        # only track outcomes, never a reconstructed price or profit.
        voids = [k for k in s["refs"] if refs[k]["status"] == "VOID"]
        if (s["kind"] in ("SGP", "SGP+") and len(voids) == 1
                and all(tickets[k]["book"] == "BetMGM" for k in s["refs"])
                and refs[voids[0]]["leg_results"][0]["reason"] == "Official NHL scratch"):
            states.discard("VOID")
        outcomes[s["kind"]] = ("Review" if "INVALID" in states or "VOID" in states else
                               "Pending" if "PENDING" in states else
                               "Hit" if states == {"WIN"} else "Miss")
    return refs, outcomes


COMBO_KINDS = ("Parlay", "SGP", "SGP+")


def _combo_totals(outcomes):
    counts = {}
    for kind in (*COMBO_KINDS, "Overall"):
        states = [status for name, status in outcomes if kind == "Overall" or name == kind]
        wins, losses = states.count("Hit"), states.count("Miss")
        counts[kind] = dict(wins=wins, losses=losses, pending=states.count("Pending"),
                            review=states.count("Review"),
                            hit_pct=100 * wins / (wins + losses) if wins + losses else None)
    return counts


def combo_record(docs, saved):
    """Count each dated report slip once, independently of priced tickets."""
    days, all_outcomes = {}, []
    for day in sorted(docs.keys() | saved.keys(), reverse=True):
        entry = saved.get(day)
        doc = docs[day] if day in docs else saved[day]["lock"]
        if doc["date"] != day or (entry is not None and entry["lock"] != doc):
            raise ValueError(f"Conflicting SSQ report on {day}")
        refs, outcomes = evaluate(doc, entry)
        if len(outcomes) != len(doc["combos"]):
            raise ValueError(f"Ambiguous SSQ combo type on {day}")
        if entry is not None:
            props = {key: ref["status"] for key, ref in refs.items()}
            if entry.get("outcomes", outcomes) != outcomes or entry.get("props", props) != props:
                raise ValueError(f"SSQ report grades disagree on {day}")
        days[day] = dict(doc=doc, refs=refs, outcomes=outcomes,
                         totals=_combo_totals(outcomes.items()))
        all_outcomes.extend(outcomes.items())
    return dict(days=days, totals=_combo_totals(all_outcomes))


if __name__ == "__main__":
    print(freeze_report(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))))
