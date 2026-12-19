"""Read only SSQ locks and NHL gamecenter. Write only the SSQ result snapshot."""
import subprocess
from collections import defaultdict
from copy import deepcopy
from datetime import datetime, date, timedelta

from ssq_grading import grade_tickets
from ssq_reports import reports, check_report, evaluate
from ssq_store import ROOT, CT, check_lock, local_locks, local_results, replay, dump


def publication(path):
    # The job checks out full history. Replacements, deletes and backfills fail closed.
    history = subprocess.check_output(
        ["git", "log", "--format=%cI", "--", path.name],
        cwd=path.parent, text=True).strip().splitlines()
    if len(history) != 1 or not history[0]:
        raise ValueError(f"Expected one public pregame commit for {path.name}")
    return history[0]


def _update(folder, locks, slates, today, fetch, published, check):
    if slates.keys() - locks.keys():
        raise ValueError("A published lock is missing")
    errors = []
    for day, doc in locks.items():
        stamped = published(folder / f"{day}.json")
        check(doc, day, stamped)
        prev = slates.get(day)
        if prev and (doc != prev["lock"] or stamped != prev["published_utc"]):
            raise ValueError(f"Changed published ticket on {day}")
        if date.fromisoformat(day) >= today:
            continue
        entry = slates.setdefault(day, {"lock": doc, "published_utc": stamped, "games": {}})
        by_game = defaultdict(list)
        for ticket in doc["tickets"]:
            for leg in ticket["legs"]:
                by_game[leg["game_id"]].append(leg)
        for gid, legs in by_game.items():
            prior = entry["games"].get(str(gid), [])
            # Recheck recent official corrections and unresolved legs every morning.
            def states(rows):
                return [r["status"] for t in grade_tickets(doc["tickets"], rows)
                        for leg, r in zip(t["legs"], t["leg_results"]) if leg["game_id"] == gid]
            before = states(prior)
            if (today - date.fromisoformat(day) > timedelta(days=3) and
                    before and "PENDING" not in before):
                continue
            try:
                rows = fetch(day, gid, legs)
                after = states(rows)
                if (not rows or any(a == "PENDING" and b != "PENDING"
                                    for a, b in zip(after, before))):
                    if prior:
                        errors.append(f"{gid} incomplete refresh, previous results retained")
                    continue
                entry["games"][str(gid)] = rows
            except Exception as exc:
                errors.append(f"{gid} still awaiting complete results ({type(exc).__name__})")
    return errors


def run(root, today, fetch, published=publication):
    locks = local_locks(root)
    old = local_results(root)
    data = deepcopy(old)
    slates = data["slates"]
    errors = _update(root / "locks", locks, slates, today, fetch, published, check_lock)
    # Evaluate the addendum separately. Its component props never enter the unit record.
    try:
        saved = deepcopy(data.get("reports", {}))
        docs = reports(root)
        errors.extend(_update(root / "reports", docs, saved, today, fetch, published, check_report))
        for day, entry in saved.items():
            refs, outcomes = evaluate(docs[day], entry)
            entry["outcomes"] = outcomes
            entry["props"] = {k: v["status"] for k, v in refs.items()}
        if saved:
            data["reports"] = saved
    except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        errors.append(f"SSQ report verification failed ({type(exc).__name__})")
    replay(data, locks)
    historical, history_totals = replay(data, {k: v["lock"] for k, v in slates.items()})
    if slates:
        data["totals"] = history_totals
    if data != old:
        path = root / "results.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(dump(data), encoding="utf-8")
        temp.replace(path)
    print(f"{len(locks)} locked day(s). {len(historical)} tickets due. "
          f"{history_totals[-1]['bets']} decisions, {history_totals[-1]['pending']} pending.")
    for item in errors:
        print("::warning::" + item)
    return errors


if __name__ == "__main__":
    from ssq_official import fetch_rows
    if run(ROOT, datetime.now(CT).date(), fetch_rows):
        raise SystemExit(1)
