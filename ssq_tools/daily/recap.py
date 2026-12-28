"""Read-only SSQ recap. Only priced tickets enter the unit ledger."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

sys.path[:0] = [str(p) for p in Path(__file__).resolve().parents[1:3]]
from ssq_grading import summarize
from ssq_reports import evaluate, reports
from ssq_store import dump, local_locks, replay


def count_combos(rows):
    def count(states):
        w, l = states.count("Hit"), states.count("Miss")
        return dict(wins=w, losses=l, pending=states.count("Pending"),
                    review=states.count("Review"), hit_pct=100*w/(w+l) if w+l else None)

    out = {kind: count([s for k, s in rows if k == kind])
           for kind in ("Parlay", "SGP", "SGP+")}
    out["Overall"] = count([s for _, s in rows])
    return out


def legs(t, results):
    return [dict(player=leg["player"], game=leg["game"], market=leg["market"],
                 line=leg["line"], **grade)
            for leg, grade in zip(t["legs"], results)]


def recap(data, root=None):
    """Replay a results snapshot. Optionally include pending locks from a checkout."""
    settled, totals = replay(data, {})
    if data.get("totals", totals) != totals:
        raise ValueError("Saved SSQ totals disagree with the priced ticket replay")
    docs = {} if root is None else reports(root)
    if root is not None:
        settled, totals = replay(data, local_locks(root))
    by_date = defaultdict(list)
    for ticket in settled:
        by_date[ticket["date"]].append(ticket)
    for day, entry in data.get("reports", {}).items():
        if docs.setdefault(day, entry["lock"]) != entry["lock"] or day != entry["lock"]["date"]:
            raise ValueError(f"Conflicting SSQ report on {day}")

    days, all_combos = {}, []
    for day in sorted(set(by_date) | set(docs), reverse=True):
        rows = by_date[day]
        tickets = [dict(id=t["id"], category=t["category"], status=t["status"],
                        units=t["units"], odds=t["odds"], book=t["book"],
                        legs=legs(t, t["leg_results"])) for t in rows]
        outcomes, combos = [], []
        if day in docs:
            doc = docs[day]
            entry = data.get("reports", {}).get(day)
            refs, states = evaluate(doc, entry)
            if len(states) != len(doc["combos"]):
                raise ValueError(f"Multiple combos of one kind cannot be distinguished on {day}")
            props = {k: v["status"] for k, v in refs.items()}
            if entry and (entry.get("outcomes", states) != states or entry.get("props", props) != props):
                raise ValueError(f"Saved SSQ report grades disagree with replay on {day}")
            by_id = {t["id"]: t for t in doc["tickets"]}
            for slip in doc["combos"]:
                kind = slip["kind"]
                status = states[kind]
                outcomes.append((kind, status))
                combos.append(dict(kind=kind, status=status, legs=[
                    legs(by_id[key], refs[key]["leg_results"])[0] for key in slip["refs"]]))
        all_combos.extend(outcomes)
        days[day] = dict(priced=summarize(rows), tickets=tickets,
                         hit_only=count_combos(outcomes), combos=combos)
    return dict(lifetime=dict(priced=totals, hit_only=count_combos(all_combos)), days=days)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", help="Path to ssq/results.json or - for standard input")
    parser.add_argument("--root", type=Path, help="Optional ssq folder with locks and reports")
    args = parser.parse_args()
    source = json.load(sys.stdin) if args.results == "-" else json.loads(Path(args.results).read_bytes())
    print(dump(recap(source, args.root)), end="")
