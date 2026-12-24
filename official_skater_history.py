"""Recover official skater PP usage and credits for a supplied set of final games.

The compact snapshot stores each side's skaters as [NHL ID, PP seconds,
PP goals, PP assists]. New games use the NHL Event Summary for PP time
and Gamecenter for player identity and scoring. No schedule or odds reads.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import re

import pandas as pd
import requests


_SEASON = 20262027
_API = "https://api-web.nhle.com/v1/gamecenter"
_HEADERS = ["TOT", "SHF", "AVG", "PP", "SH", "EV"]
_COLUMNS = ["gameId", "gameDate", "teamAbbrev", "opponentTeamAbbrev",
            "playerId", "ppTimeOnIce", "ppGoals", "ppAssists", "ppPoints",
            "gamesPlayed", "homeRoad"]


@lru_cache(maxsize=1)
def _archive():
    source = json.loads(Path(__file__).with_name("official_skater_history.json").read_bytes())
    rows = {r[0]: r for r in source["games"]}
    if source["season"] != _SEASON or len(rows) != len(source["games"]):
        raise ValueError("Invalid NHL skater archive")
    return rows


def _time_tables(content, game_id):
    # The same sweater number can belong to a player on each side.
    text = content.decode("latin1")
    if not re.search(r">Game\s+0*" + str(game_id % 10000) + r"\s*<", text):
        raise ValueError(f"Wrong NHL Event Summary for {game_id}")
    tables = []
    for tr in re.findall(r"<tr\b[^>]*>(.*?)</tr>", text, re.I | re.S):
        cells = [re.sub(r"<[^>]*>", "", item).strip()
                 for item in re.findall(r"<td\b[^>]*>(.*?)</td>", tr, re.I | re.S)]
        if cells == _HEADERS:
            tables.append({})
        if len(cells) != 25 or not cells[0].isdigit() or cells[1] == "G":
            continue
        number = int(cells[0])
        if not tables or number in tables[-1] or not re.fullmatch(r"\d+:[0-5]\d", cells[12]):
            raise ValueError(f"Invalid NHL skater PP time for {game_id}")
        minutes, seconds = map(int, cells[12].split(":"))
        tables[-1][number] = (cells[1], minutes * 60 + seconds)
    if len(tables) != 2:
        raise ValueError(f"Missing NHL Event Summary team for {game_id}")
    return tables


def _parse(game, box, landing, event):
    gid, day, away, home = game[:4]
    for doc in (box, landing):
        if (doc["id"], doc["gameDate"], doc["awayTeam"]["abbrev"], doc["homeTeam"]["abbrev"]) != (gid, day, away, home):
            raise ValueError(f"Unexpected Gamecenter teams or date for {gid}")
        if doc["season"] != _SEASON or doc["gameType"] != 2 or doc["gameState"] not in {"FINAL", "OFF"}:
            raise ValueError(f"Non-final or wrong season game {gid}")
    tables = _time_tables(event, gid)
    rows = [gid, day, away, home]
    members, goalies = {}, set()
    for i, side in enumerate(("awayTeam", "homeTeam")):
        players = box["playerByGameStats"][side]
        club = rows[i + 2]
        goalies.update((club, p["playerId"]) for p in players["goalies"])
        skaters = players["forwards"] + players["defense"]
        if len(skaters) != len(tables[i]) or {p["sweaterNumber"] for p in skaters} != set(tables[i]):
            raise ValueError(f"Skater rosters disagree for {gid}")
        team = []
        for p in skaters:
            position, seconds = tables[i][p["sweaterNumber"]]
            if position != p["position"]:
                raise ValueError(f"Skater position disagrees for {gid}")
            pid = p["playerId"]
            members[club, pid] = p
            team.append([pid, seconds, p["powerPlayGoals"], 0])
        rows.append(team)

    goals, assists = Counter(), Counter()
    for period in landing["summary"]["scoring"]:
        if period["periodDescriptor"]["periodType"] == "SO":
            continue
        for goal in period["goals"]:
            if goal["strength"] != "pp":
                continue
            club = goal["teamAbbrev"]["default"]
            scorer = goal["playerId"]
            if (club, scorer) not in members:
                raise ValueError(f"Missing PP scorer for {gid}")
            goals[club, scorer] += 1
            helpers = [p["playerId"] for p in goal["assists"]]
            if len(helpers) > 2 or scorer in helpers or len(set(helpers)) != len(helpers):
                raise ValueError(f"Invalid PP assists for {gid}")
            for pid in helpers:
                if (club, pid) in goalies:
                    continue  # The official skater report excludes goalie points.
                if (club, pid) not in members:
                    raise ValueError(f"Missing PP assister for {gid}")
                assists[club, pid] += 1
    for club, team in zip((away, home), rows[4:]):
        for player in team:
            key = (club, player[0])
            if goals[key] != player[2] or assists[key] > members[key]["assists"]:
                raise ValueError(f"PP scoring reports disagree for {gid}")
            player[3] = assists[key]
    _validate(game, rows)
    return rows


def _validate(game, rows):
    gid = game[0]
    if len(rows) != 6 or tuple(rows[:4]) != tuple(game[:4]):
        raise ValueError(f"Wrong skater game identity for {gid}")
    seen = set()
    for side, pp in zip(rows[4:], game[4:]):
        if not 15 <= len(side) <= 18:
            raise ValueError(f"Unexpected skater count for {gid}")
        for record in side:
            pid, seconds, goals, assists = record
            if (any(type(n) is not int or n < 0 for n in record)
                    or not pid or pid in seen or seconds > pp[2]):
                raise ValueError(f"Invalid skater record for {gid}")
            seen.add(pid)
        if sum(r[2] for r in side) != pp[0] or sum(r[3] for r in side) > 2 * pp[0]:
            raise ValueError(f"Skater PP credits disagree with team report for {gid}")


def _get(url):
    response = requests.get(url, timeout=(5, 12))
    response.raise_for_status()
    return response


@lru_cache(maxsize=1024)
def _fetch(game, box_loader):
    gid = game[0]
    box = box_loader(gid) if box_loader else _get(f"{_API}/{gid}/boxscore").json()
    landing = _get(f"{_API}/{gid}/landing").json()
    event = _get(f"https://www.nhl.com/scores/htmlreports/{_SEASON}/ES{gid % 1000000:06}.HTM")
    return _parse(game, box, landing, event.content)


def skater_report(history, box_loader=None):
    """Return only supplied games, rejecting duplicates or incomplete reports."""
    games = list(history)
    if len({g[0] for g in games}) != len(games):
        raise ValueError("Duplicate game in NHL skater history")
    archive = _archive()

    def collect(g):
        if len(g) != 6 or not str(g[0]).startswith("202602") or g[2] == g[3]:
            raise ValueError("Invalid NHL game in skater history")
        if g[0] in archive:
            row = archive[g[0]]
            _validate(g, row)
            return row
        return _fetch((*g[:4], tuple(g[4]), tuple(g[5])), box_loader)

    data = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for gid, day, away, home, a, h in pool.map(collect, games):
            for club, opp, side, team in ((away, home, "R", a), (home, away, "H", h)):
                for pid, seconds, goals, assists in team:
                    data.append((gid, day, club, opp, pid, seconds, goals, assists,
                                 goals + assists, 1, side))
    return pd.DataFrame(data, columns=_COLUMNS).sort_values(
        ["gameDate", "gameId", "playerId"], ignore_index=True)
