"""Append completed NHL games to the four matchup files in a grading checkout."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

import official_display_history as display
import official_skater_history as skaters
import official_tracker_history as nhl

FILES = ("pp_official_game_history.json", "official_team_summaries.json",
         "official_skater_history.json", "official_display_history.json")


def _check(docs):
    first = docs[0]
    ids = [g[:4] for g in first["games"]]
    if not ids or len({g[0] for g in ids}) != len(ids):
        raise ValueError("Empty or duplicate NHL game history")
    for doc in docs:
        if (doc["season"] != nhl.SEASON or doc["through"] != first["through"]
                or [g[:4] for g in doc["games"]] != ids
                or any(g[1] > first["through"] for g in ids)):
            raise ValueError("Matchup histories disagree on season, cutoff or game identities")


def _collect(row):
    game = nhl._extension(row)
    gid, day, away, home, a, b = game
    summary = nhl.summary_row(nhl.boxscore(gid))
    if summary[:4] != row:
        raise ValueError(f"Wrong NHL boxscore for {gid}")
    sk = skaters._fetch((gid, day, away, home, tuple(a), tuple(b)), nhl.boxscore)
    skaters._validate(game, sk)
    form = list(row)
    for side, roster in enumerate(sk[4:]):
        team = []
        for pid, seconds, goals, assists in roster:
            line = display._values(gid, day, away, home, side, pid, ("", {}), nhl.boxscore)
            if (not line or any(type(v) is not int or v < 0 for v in line)
                    or goals > line[0] or assists > line[1] or seconds > line[3] or not line[3]):
                raise ValueError(f"Invalid skater totals for {gid}, player {pid}")
            team.append([pid, *line])
        form.append(team)
    return game, summary, sk, form


def update(root, before):
    if not date(2026, 9, 29) < before < date(2027, 7, 1):
        raise ValueError("Outside the supported NHL season")
    docs = [json.loads((root / name).read_bytes()) for name in FILES]
    _check(docs)
    start = date.fromisoformat(docs[0]["through"]) + timedelta(days=1)
    if start >= before:
        return f"Matchup archives already current through {docs[0]['through']}"
    scheduled = sorted(nhl._scheduled(start, before), key=lambda g: (g[1], g[0]))
    seen = {row[0] for row in docs[0]["games"]}
    for gid, day, away, home in scheduled:
        if gid in seen or not start <= date.fromisoformat(day) < before or away == home:
            raise ValueError(f"Invalid new schedule entry {gid}")
        seen.add(gid)
    with ThreadPoolExecutor(max_workers=3) as pool:
        additions = list(pool.map(_collect, scheduled))
    if additions:
        nhl.team_reports([r[0] for r in additions], before)
    through = (before - timedelta(days=1)).isoformat()
    for i, doc in enumerate(docs):
        doc["games"].extend(row[i] for row in additions)
        doc["through"] = through
    if additions:
        docs[1]["sources"][-1] = "NHL Gamecenter final boxscores from Dec 12, 2026 onward"
    _check(docs)
    # Nothing is staged in Git unless every file succeeds. Publish in one commit.
    with TemporaryDirectory(dir=root) as tmp:
        for name, doc in zip(FILES, docs):
            path = Path(tmp) / name
            path.write_bytes((json.dumps(doc, separators=(",", ":")) + "\n").encode())
            if json.loads(path.read_bytes()) != json.loads(json.dumps(doc)):
                raise ValueError(f"Serialization failed for {name}")
        for name in FILES:
            (Path(tmp) / name).replace(root / name)
    return f"Matchup archives through {through}: {len(additions)} games added, {len(seen)} total"


if __name__ == "__main__":
    print(update(Path(__file__).resolve().parent, datetime.now(ZoneInfo("America/Chicago")).date()))

