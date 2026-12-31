"""Read-only NHL Gamecenter adapter for SSQ's frozen over tickets."""
from collections import Counter
from datetime import date as Date, datetime, timezone
from decimal import Decimal, InvalidOperation
from functools import cache, partial
from http.client import HTTPException
import re
import json
from urllib.request import Request, urlopen

_FINAL = {"FINAL", "OFF"}
_SIDES = ("awayTeam", "homeTeam")


def _read(game, kind):
    url = f"https://api-web.nhle.com/v1/gamecenter/{game}/{kind}"
    request = Request(url, headers={"Accept": "application/json", "User-Agent": "SSQ-Picks/2.0"})
    try:
        with urlopen(request, timeout=15) as response:
            return json.load(response)
    except (OSError, HTTPException, ValueError) as exc:
        raise RuntimeError(f"NHL {kind} unavailable for game {game}: {exc}") from exc


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _id(value):
    n = Decimal(str(value))
    _require(n.is_finite() and 0 < n < 10**12 and n == n.to_integral_value(), "Invalid ID")
    return int(n)


def _count(n):
    _require(type(n) is int and n >= 0, "Invalid official count")
    return n


def _identity(data, day, game):
    _require(_id(data["id"]) == game and data["gameDate"] == day, "NHL game or slate date mismatch")
    teams = tuple(data[side]["abbrev"] for side in _SIDES)
    _require(all(isinstance(t, str) and t for t in teams) and teams[0] != teams[1], "Invalid NHL teams")
    start = datetime.fromisoformat(data["startTimeUTC"].replace("Z", "+00:00"))
    _require(start.tzinfo is not None, "Missing official start timezone")
    _require(isinstance(data["gameState"], str) and data["gameState"], "Missing NHL game status")
    return teams, start.astimezone(timezone.utc)


def _scoring(box, landing, teams):
    # Independent assist accounting prevents an incomplete scoring feed from
    # turning a missing power-play assist into a false zero.
    goals, assists, ppg, ppa, totals = (Counter() for _ in range(5))
    events = set()
    periods = landing["summary"]["scoring"]
    _require(isinstance(periods, list) and periods, "Missing official scoring periods")
    for period in periods:
        kind = period["periodDescriptor"]["periodType"]
        if kind == "SO":
            continue
        _require(kind in {"REG", "OT"} and isinstance(period["goals"], list), "Malformed scoring period")
        for goal in period["goals"]:
            event = _id(goal["eventId"])
            _require(event not in events, "Duplicate goal event")
            events.add(event)
            team = goal["teamAbbrev"]["default"]
            strength = goal["strength"]
            _require(team in teams and strength in {"ev", "pp", "sh"}, "Unknown scoring team or strength")
            scorer = _id(goal["playerId"])
            _require(isinstance(goal["assists"], list), "Incomplete assist data")
            helpers = [_id(a["playerId"]) for a in goal["assists"]]
            _require(len(helpers) <= 2 and len(set(helpers + [scorer])) == len(helpers)+1,
                     "Invalid scoring credits")
            totals[team] += 1
            goals[team, scorer] += 1
            if strength == "pp":
                ppg[team, scorer] += 1
            for helper in helpers:
                assists[team, helper] += 1
                if strength == "pp":
                    ppa[team, helper] += 1
    scores = [_count(box[s]["score"]) for s in _SIDES]
    _require(scores == [_count(landing[s]["score"]) for s in _SIDES], "NHL score mismatch")
    shootout = box["gameOutcome"]["lastPeriodType"] == "SO"
    _require(scores[0] != scores[1], "Unsettled final score")
    for team, score in zip(teams, scores):
        bonus = int(shootout and score == max(scores))
        _require(totals[team] + bonus == score, "Incomplete NHL scoring summary")
    return goals, assists, ppg, ppa


def _scratches(day, game, teams, start, read):
    """Only the final game's own, unambiguous team scratch list is proof."""
    try:
        rail = read(game, "right-rail")
        match, = [g for g in rail["seasonSeries"] if _id(g["id"]) == game]
        if match["gameState"] not in _FINAL or _identity(match, day, game) != (teams, start):
            return {}
        found = {}
        for side, team in zip(_SIDES, teams):
            for item in rail["gameInfo"][side]["scratches"]:
                pid = _id(item["id"])
                if pid in found:
                    return {}
                found[pid] = team
        return found
    except (RuntimeError, OSError, KeyError, TypeError, AttributeError, ValueError, InvalidOperation):
        return {}


def _rows(day, game, legs, read):
    box = read(game, "boxscore")
    teams, start = _identity(box, day, game)
    requested = {}
    for leg in legs:
        _require(_id(leg["game_id"]) == game and leg["game"] == "@".join(teams),
                 "Frozen game identity mismatch")
        player, team = _id(leg["player_id"]), leg["team"]
        _require(team in teams and requested.setdefault(player, team) == team, "Frozen team mismatch")
    if box["gameState"] not in _FINAL:
        return []
    landing = read(game, "landing")
    _require(_identity(landing, day, game) == (teams, start), "NHL teams or start time mismatch")
    if landing["gameState"] not in _FINAL:
        return []
    _require(not box.get("limitedScoring") and not landing.get("limitedScoring"), "Limited scoring feed")
    goals, assists, ppg, ppa = _scoring(box, landing, teams)
    players = {}
    for side, team in zip(_SIDES, teams):
        for position in ("forwards", "defense"):
            skaters = box["playerByGameStats"][side][position]
            _require(isinstance(skaters, list), "Missing NHL skater list")
            for skater in skaters:
                pid = _id(skater["playerId"])
                _require(pid not in players, "Duplicate NHL player ID")
                _require(_count(skater["powerPlayGoals"]) == ppg[team, pid],
                         f"Power-play scoring disagreement for NHL player {pid}")
                players[pid] = team, skater
    scratches = _scratches(day, game, teams, start, read) if requested.keys() - players.keys() else {}
    rows = []
    for pid, team in requested.items():
        row = dict(Date=day, Game_ID=game, Player_ID=pid, Resolved_Game_ID=game,
                   StartTimeUTC=start.isoformat(), Grade_Status="NO_PLAYER")
        rows.append(row)
        if pid not in players:
            if scratches.get(pid) == team:
                row.update(Grade_Status="VOID", Resolved_Player_ID=pid,
                           Void_Reason="Official NHL scratch", Scratch_Team=team,
                           Scratch_Source=f"https://api-web.nhle.com/v1/gamecenter/{game}/right-rail")
            continue
        actual_team, skater = players[pid]
        _require(actual_team == team, f"Team mismatch for NHL player {pid}")
        # A roster listing alone cannot establish game participation.
        toi = skater.get("toi")
        if not isinstance(toi, str) or not re.fullmatch(r"[0-9]{1,3}:[0-5][0-9]", toi) or not int(toi.replace(":", "")):
            row["Grade_Status"] = "UNVERIFIED_TOI"
            continue
        g, a, pts, shots, pg = (_count(skater[k]) for k in ("goals", "assists", "points", "sog", "powerPlayGoals"))
        _require((g, a, pg) == (goals[team, pid], assists[team, pid], ppg[team, pid]) and pts == g + a,
                 f"Scoring credits mismatch for NHL player {pid}")
        row.update(Grade_Status="FINAL", Resolved_Player_ID=pid, Actual_Goal=g, Actual_Assists=a,
                   Actual_Points=pts, Actual_SOG=shots, Actual_PPP=pg + ppa[team, pid])
    return rows


def fetch_rows(date, game_id, legs, *, read=None):
    """Return one grading row per requested skater. Live games yield no rows.

    Pass these rows directly to ssq_grading.grade_tickets, which also checks
    the lock against this official start and keeps NO_PLAYER unresolved.
    """
    try:
        _require(Date.fromisoformat(date).isoformat() == date, "Invalid slate date")
        return _rows(date, _id(game_id), legs, read or _read)
    except (KeyError, IndexError, TypeError, ValueError, AttributeError, InvalidOperation, OverflowError) as exc:
        raise ValueError(f"NHL game {game_id} cannot be verified: {exc}") from exc


def morning_fetcher():
    """Share one official game snapshot across priced tickets and report legs."""
    return partial(fetch_rows, read=cache(_read))
