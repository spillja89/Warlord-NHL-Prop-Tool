"""SSQ 2.0 paper picks. A new dated document is sealed once, before any leg starts."""
import json
import re
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

from ssq_grading import validate_ticket, _utc, grade_tickets, summarize

CT = ZoneInfo("America/Chicago")
ROOT = Path(__file__).resolve().parent / "ssq"
SCHEMA = 1


def dump(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n"


def check_lock(doc, day, published=None):
    if (doc["schema"] != SCHEMA or doc["date"] != day or
            not isinstance(doc["tickets"], list) or not doc["tickets"]):
        raise ValueError("Invalid or empty SSQ slate")
    lock = _utc(doc["locked_utc"])
    if lock.astimezone(CT).date() != date.fromisoformat(day):
        raise ValueError("Wrong lock day")
    ids, identities, games = set(), set(), {}
    for t in doc["tickets"]:
        error = validate_ticket(t)
        if error:
            raise ValueError(error)
        if (t["date"] != day or t["locked_utc"] != doc["locked_utc"] or
                t["id"] in ids or type(t["odds"]) is not int):
            raise ValueError("Inconsistent lock details or duplicate ID")
        ids.add(t["id"])
        if not t.get("rationale", "").strip():
            raise ValueError("A pick needs a reason")
        source = urlparse(t["source"])
        if source.scheme != "https" or not source.hostname or source.username:
            raise ValueError("Provide the public source of the ticket price")
        identity = []
        for leg in t["legs"]:
            start, quote = _utc(leg["start_utc"]), _utc(leg["odds_utc"])
            if start.astimezone(CT).date().isoformat() != day or quote.astimezone(CT).date().isoformat() != day:
                raise ValueError("Game and quote must be for this Central slate")
            if published and not lock <= _utc(published) < start:
                raise ValueError("Publication must be after the lock and before every game")
            if (not leg["player"].strip() or not re.fullmatch("[A-Z]{3}@[A-Z]{3}", leg["game"]) or
                    leg["team"] not in leg["game"].split("@") or
                    type(leg["player_id"]) is not int or type(leg["game_id"]) is not int):
                raise ValueError("Invalid player, team, or game")
            game = (leg["game"], start)
            if games.setdefault(leg["game_id"], game) != game:
                raise ValueError("Conflicting game identity")
            identity.append((leg["game_id"], leg["player_id"], leg["market"], float(leg["line"])))
        key = tuple(sorted(identity))
        if key in identities:
            raise ValueError("Duplicate ticket, including across categories")
        identities.add(key)
    return doc


def check_starts(tickets, day):
    from ssq_official import _identity, _read
    checked = {}
    for t in tickets:
        for leg in t["legs"]:
            gid = leg["game_id"]
            if type(gid) is not int or gid < 1:
                raise ValueError("Use the official NHL game ID")
            if gid not in checked:
                game = _read(gid, "landing")
                if game["gameState"] not in {"FUT", "PRE"} or game["gameScheduleState"] != "OK":
                    raise ValueError("NHL game is not scheduled and pregame")
                checked[gid] = _identity(game, day, gid)
            teams, start = checked[gid]
            if "@".join(teams) != leg["game"] or start != _utc(leg["start_utc"]):
                raise ValueError("Matchup or puck drop changed. Recheck the ticket")


def freeze(draft, root=ROOT):
    """Owner tool. Never accept a supplied date or lock time, never replace a slate."""
    check_starts(draft["tickets"], datetime.now(CT).astimezone(CT).date().isoformat())
    now = datetime.now(timezone.utc).replace(microsecond=0)
    day = now.astimezone(CT).date().isoformat()
    stamp = now.isoformat().replace("+00:00", "Z")
    tickets = [dict(id=f"{day}-{i:02d}", date=day, locked_utc=stamp,
                    **{k: t[k] for k in ("category", "odds", "book", "source", "rationale", "legs")})
               for i, t in enumerate(draft["tickets"], 1)]
    doc = check_lock(dict(schema=SCHEMA, date=day, locked_utc=stamp, tickets=tickets), day)
    path = root / "locks" / f"{day}.json"
    payload = dump(doc)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(payload)
    return path


def empty_results():
    return {"schema": SCHEMA, "slates": {}}


def local_results(root=ROOT):
    path = root / "results.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else empty_results()


def replay(results, locks):
    """Never mix a result with another edition of a lock."""
    if results["schema"] != SCHEMA:
        raise ValueError("Unknown grade format")
    documents = dict(locks)
    rows = []
    for day, entry in results["slates"].items():
        doc = entry["lock"]
        check_lock(doc, day, entry["published_utc"])
        if documents.setdefault(day, doc) != doc:
            raise ValueError(f"Conflicting SSQ lock on {day}")
        for game, facts in entry["games"].items():
            if any(str(r["Game_ID"]) != game or r["Date"] != day for r in facts):
                raise ValueError("Mismatched official results")
            rows.extend(facts)
    tickets = [t for d in sorted(documents, reverse=True)
               for t in check_lock(documents[d], d)["tickets"]]
    graded = grade_tickets(tickets, rows)
    return graded, summarize(graded)


def local_locks(root=ROOT):
    return {path.stem: check_lock(json.loads(path.read_text(encoding="utf-8")), path.stem)
            for path in sorted((root / "locks").glob("*.json"))}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Use python ssq_store.py PATH_TO_DRAFT.json")
    print(freeze(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))))
