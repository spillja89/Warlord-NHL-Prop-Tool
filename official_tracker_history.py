"""Pregame-only official history shared by the tracker, moves and Forge.

The NHL Stats season report may reject game-level requests. The alternative
is the same games from NHL Gamecenter, checked once against a complete schedule.
No current-slate results, estimates, or previously graded rows enter this path.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from functools import lru_cache
import json
from pathlib import Path

import pandas as pd

import pp_gamecenter_recovery as gc

SEASON = 20262027
SOURCE = "NHL game reports"
DAY = timedelta(days=1)


@lru_cache(maxsize=1)
def _summaries():
    data = json.loads(Path(__file__).with_name("official_team_summaries.json").read_bytes())
    by_game = {row[0]: row for row in data["games"]}
    if data["season"] != SEASON or len(by_game) != len(data["games"]):
        raise ValueError("Invalid NHL summary archive")
    return by_game


@lru_cache(maxsize=1400)
def boxscore(game_id):
    box = gc._get(f"{gc.API}/gamecenter/{game_id}/boxscore").json()
    if (box["id"] != game_id or box["season"] != SEASON or box["gameType"] != 2
            or box["gameState"] not in gc.FINAL):
        raise ValueError(f"Missing final NHL boxscore for {game_id}")
    return box


def summary_row(box):
    away, home = box["awayTeam"], box["homeTeam"]
    a, b = away["score"], home["score"]
    period = box["gameOutcome"]["lastPeriodType"]
    if (a == b or period not in {"REG", "OT", "SO"}
            or (period != "REG" and abs(a-b) != 1)):
        raise ValueError(f"Invalid NHL outcome for {box['id']}")
    # Team goal counts exclude the shootout decider. Standings points do not.
    ga, gb = (min(a, b),) * 2 if period == "SO" else (a, b)
    loser = int(period != "REG")
    return [box["id"], box["gameDate"], away["abbrev"], home["abbrev"],
            away["sog"], home["sog"], ga, gb, 2 if a > b else loser, 2 if b > a else loser]


def _scheduled(start, before):
    """Require every calendar day, including off-days. One request per week."""
    while start < before:
        weeks = gc._get(f"{gc.API}/schedule/{start.isoformat()}").json()["gameWeek"]
        days = {d["date"]: d for d in weeks}
        if start.isoformat() not in days or len(days) != len(weeks):
            raise ValueError(f"Incomplete NHL schedule on {start}")
        while start < before and start.isoformat() in days:
            entry = days[start.isoformat()]
            if entry["numberOfGames"] != len(entry["games"]):
                raise ValueError(f"Incomplete NHL games on {start}")
            for g in entry["games"]:
                if g["gameType"] != 2 or g.get("gameScheduleState") in {"PPD", "CNCL"}:
                    continue
                if g["season"] != SEASON or g["gameState"] not in gc.FINAL:
                    raise ValueError(f"Unfinished prior NHL game {g['id']}")
                yield [g["id"], entry["date"], g["awayTeam"]["abbrev"], g["homeTeam"]["abbrev"]]
            start += DAY


def _extension(row):
    # Check dates and both team identities before accepting mirrored PP/PK rows.
    box = boxscore(row[0])
    if summary_row(box)[:4] != row:
        raise ValueError(f"NHL schedule and game disagree for {row[0]}")
    return [*row, *gc._game(row[0], SEASON)]


@lru_cache(maxsize=3)
def official_games(before):
    archive = gc._archive()
    if archive["season"] != SEASON or not date(2026, 9, 29) < before < date(2027, 7, 1):
        raise ValueError("Outside NHL archive season")
    cutoff = date.fromisoformat(archive["through"])
    rows = [g for g in archive["games"] if g[1] < before.isoformat()]
    # A truncated archive must never silently shorten a recent window.
    saved = {gid for gid, row in _summaries().items() if row[1] <= archive["through"]
             and row[1] < before.isoformat()}
    if any(g[1] > archive["through"] for g in rows) or {g[0] for g in rows} != saved:
        raise ValueError("NHL summary and PP archive coverage differ")
    if before > cutoff + DAY:
        with ThreadPoolExecutor(max_workers=3) as pool:
            rows.extend(pool.map(_extension, _scheduled(cutoff + DAY, before)))
    if not rows or len({r[0] for r in rows}) != len(rows):
        raise ValueError("Missing or repeated NHL games")
    return sorted(rows, key=lambda r: (r[1], r[0]))


def team_reports(history, before):
    summary = _summaries()
    rows = {"summary": [], "powerplay": [], "penaltykill": []}
    codes = {}
    seen = set()
    for game in history:
        gid, day, away, home, a, b = game
        if (gid in seen or not str(gid).startswith("202602") or away == home
                or not "2026-09-29" <= day < before.isoformat()):
            raise ValueError(f"Invalid prior game {gid}")
        seen.add(gid)
        stats = summary[gid] if gid in summary else summary_row(boxscore(gid))
        if tuple(stats[:4]) != (gid, day, away, home):
            raise ValueError(f"Conflicting NHL game identities for {gid}")
        sa, sb, ga, gb, pa, pb = stats[4:]
        if (any(type(x) is not int or x < 0 for x in [*stats[4:], *a, *b])
                or sorted((pa,pb)) not in ([0,2], [1,2]) or ga > sa or gb > sb
                or a[0] > min(a[1],ga) or b[0] > min(b[1],gb)):
            raise ValueError(f"Invalid NHL totals for {gid}")
        for team, opp, venue, own, other, sf, ag, gf, against, points in (
                (away, home, "R", a, b, sa, sb, ga, gb, pa),
                (home, away, "H", b, a, sb, sa, gb, ga, pb)):
            # Local team codes are unambiguous identities throughout these reports.
            codes[team] = team
            key = dict(gameId=gid, gameDate=day, homeRoad=venue, gamesPlayed=1,
                       teamId=team, opponentTeamAbbrev=opp)
            rows["summary"].append(dict(key, shotsForPerGame=sf, shotsAgainstPerGame=ag,
                goalsFor=gf, goalsAgainst=against, wins=int(points == 2), points=points))
            rows["powerplay"].append(dict(key, powerPlayGoalsFor=own[0],
                ppOpportunities=own[1], ppTimeOnIcePerGame=own[2]))
            rows["penaltykill"].append(dict(key, ppGoalsAgainst=other[0],
                timesShorthanded=other[1], pkTimeOnIcePerGame=other[2]))
    return {name: pd.DataFrame(data) for name, data in rows.items()}, codes


def load_reports(session, before):
    """Use verified game reports, retaining the old feed as independent backup."""
    try:
        history = official_games(before)
        reports, codes = team_reports(history, before)
    except Exception as error:
        print(f"[Integrity] NHL game history unavailable ({type(error).__name__}: {error})")
        from points_context import fetch_reports
        try:
            reports, codes = fetch_reports(session, SEASON)
            identities = None
            for key in ("summary", "powerplay", "penaltykill"):
                rows = reports[key]
                prior = rows.loc[rows.gameDate.astype(str).str[:10].lt(before.isoformat())]
                keys = set(zip(prior.gameId, prior.teamId, prior.gameDate))
                if (not keys or len(keys) != len(prior) or not set(prior.teamId).issubset(codes)
                        or (identities is not None and identities != keys)
                        or not prior.groupby("gameId").size().eq(2).all()):
                    raise ValueError("Incomplete alternate NHL source")
                identities = keys
                reports[key] = prior.copy()
        except Exception as backup_error:
            raise RuntimeError("Official matchup history unavailable from both NHL sources. "
                               "The last tracker has been preserved.") from backup_error
        return reports, codes, None, "NHL Stats"
    try:
        from official_skater_history import skater_report
        reports["skater_powerplay"] = skater_report(history, box_loader=boxscore)
    except Exception as error:
        # An unavailable skater feed never erases verified team context.
        print(f"[Integrity] Official skater history unavailable ({type(error).__name__}: {error})")
    return reports, codes, history, SOURCE


def opportunities(reports, codes, before):
    from pp_matchup_recovery import official_context
    context = official_context(before.isoformat(), reports, codes)
    return pd.DataFrame([dict(Team=team, Team_PPO_PG=r["Team_PPO_PG"],
        Team_PP_Time_PG=r["Team_PP_Time_PG"], Team_PPO_GP=r["Team_PPO_GP"],
        Team_PKO_PG=r["Opp_PKO_PG"], Team_PK_Time_PG=r["Opp_PK_Time_PG"],
        Team_PK_GA_PG=r["Opp_PK_GA_PG"], Team_PKO_GP=r["Opp_PKO_GP"])
        for team, r in context.items()])
