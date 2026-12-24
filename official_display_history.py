"""Display-only NHL form. Never feed this data to the model or the grader."""
from functools import lru_cache
import json
from pathlib import Path


@lru_cache(maxsize=1)
def _archive():
    doc = json.loads(Path(__file__).with_suffix(".json").read_bytes())
    by_game = {g[0]: g for g in doc["games"]}
    if doc["season"] != 20262027 or len(by_game) != len(doc["games"]):
        raise ValueError("Invalid display history")
    return doc["through"], by_game


def _values(game, day, away, home, side, pid, archive, box_loader):
    through, rows = archive
    if day <= through:
        row = rows.get(game)
        if not row or row[:4] != [game, day, away, home]:
            return None
        matches = [r[1:] for r in row[4 + side] if r[0] == pid]
        return matches[0] if len(matches) == 1 else None
    # Only reached for extension games already fetched and verified by the
    # official skater report. Do not call a separate API for display history.
    box = box_loader(game)
    if (box["gameState"] not in ("OFF", "FINAL") or box["season"] != 20262027
            or box["gameType"] != 2 or box.get("limitedScoring")
            or (box["id"], box["gameDate"], box["awayTeam"]["abbrev"],
                box["homeTeam"]["abbrev"]) != (game, day, away, home)):
        return None
    team = box["playerByGameStats"][("awayTeam", "homeTeam")[side]]
    found = [r for r in team["forwards"] + team["defense"] if r["playerId"] == pid]
    if len(found) != 1:
        return None
    r = found[0]
    minutes, seconds = map(int, r["toi"].split(":"))
    if not 0 <= seconds < 60 or r["points"] != r["goals"] + r["assists"]:
        return None
    return [r["goals"], r["assists"], r["sog"], 60*minutes + seconds]


def saved_logs(ids, before, report, *, box_loader=None):
    """Use a complete skater report from load_reports, never a partial season."""
    if report is None or report.empty or not "2026-09-29" < before < "2027-07-01":
        return {}
    if box_loader is None:
        from official_tracker_history import boxscore as box_loader
    archive = _archive()
    prior = report[report.gameDate < before]
    # Absent team games in the report could otherwise shorten the denominator.
    if not {gid for gid, g in archive[1].items() if g[1] < before}.issubset(set(prior.gameId)):
        return {}
    selected = prior[prior.playerId.isin([int(pid) for pid in ids])]
    saved = {}
    unavailable = set()
    for pid, group in selected.sort_values("gameDate", ascending=False).groupby("playerId"):
        if group.gameDate.duplicated().any() or group.gameId.duplicated().any():
            continue
        games = []
        for r in group.itertuples(index=False):
            if r.homeRoad not in ("R", "H") or r.gamesPlayed != 1:
                break
            side = int(r.homeRoad == "H")
            teams = [r.teamAbbrev, r.opponentTeamAbbrev]
            if r.gameId in unavailable:
                break
            try:
                stats = _values(r.gameId, r.gameDate, teams[side], teams[1-side],
                                side, pid, archive, box_loader)
            except (OSError, KeyError, TypeError, ValueError, AttributeError):
                # One unavailable box must not discard other players' complete logs.
                unavailable.add(r.gameId)
                break
            if not stats or any(type(v) is not int or v < 0 for v in stats):
                break
            g, a, shots, seconds = stats
            if (not seconds or r.ppPoints != r.ppGoals + r.ppAssists
                    or not 0 <= r.ppGoals <= g or not 0 <= r.ppAssists <= a):
                break
            games.append(dict(d=r.gameDate, g=g, a=a, s=shots, pp=r.ppPoints,
                              toi=f"{seconds//60}:{seconds%60:02d}", h=r.homeRoad))
        # The card includes season and venue splits, so require ALL prior GP,
        # even when the last 20 could be shown with a partial season.
        if games and len(games) == len(group):
            saved[str(pid)] = json.dumps(dict(player_id=str(pid), as_of=before,
                season="2026-27", games=games), separators=(",", ":"))
    return saved
