"""Load strictly pre-slate team PP/PK context from completed official NHL games."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from functools import lru_cache
import json
from pathlib import Path
import re
import time

import pandas as pd
import requests

from pp_matchup_recovery import official_context

API = "https://api-web.nhle.com/v1"
FINAL = {"OFF", "FINAL"}
POWER_PLAY = re.compile(
    r"Power Plays \(Goals-Opp\./PPTime\)</td>.*?</table>\s*</td>\s*<td[^>]*>\s*"
    r"(\d+)-(\d+)/(\d+):(\d+)\s*</td>", re.S
)


def _get(url):
    """Retry a transient read once, without repeating the entire history."""
    for attempt in range(2):
        delay = 0.6
        try:
            response = requests.get(url, timeout=(5, 12))
            response.raise_for_status()
            return response
        except requests.HTTPError as exc:
            if attempt or exc.response is None or exc.response.status_code not in {
                408, 429, 500, 502, 503, 504
            }:
                raise
            # Do not shorten a server-specified wait or block a whole slate on it.
            after = exc.response.headers.get("Retry-After")
            if after is not None:
                if not after.isdigit() or int(after) > 3:
                    raise
                delay = max(delay, int(after))
        except requests.exceptions.SSLError:
            raise
        except (requests.Timeout, requests.ConnectionError, requests.exceptions.ChunkedEncodingError):
            if attempt:
                raise
        time.sleep(delay)


@lru_cache(maxsize=1)
def _archive():
    return json.loads(Path(__file__).with_name("pp_official_game_history.json").read_bytes())


def _schedule(team, season):
    return _get(f"{API}/club-schedule-season/{team}/{season}").json()["games"]


@lru_cache(maxsize=2048)
def _game(game_id, season):
    resource = f"GS{game_id % 1000000:06}.HTM"
    summary = _get(f"https://www.nhl.com/scores/htmlreports/{season}/{resource}")
    text = summary.content.decode("latin1")
    if not re.search(r">Game\s+0*" + str(game_id % 10000) + r"\s*<", text):
        raise ValueError(f"Wrong NHL game summary for {game_id}")
    entries = POWER_PLAY.findall(text)
    if len(entries) != 2:
        raise ValueError(f"NHL game report missing PP counts for {game_id}")

    rail = _get(f"{API}/gamecenter/{game_id}/right-rail").json()
    power_play, = [row for row in rail["teamGameStats"] if row["category"] == "powerPlay"]
    values = []
    for side, entry in zip(("awayValue", "homeValue"), entries):
        goals, opportunities, minutes, seconds = map(int, entry)
        if power_play[side] != f"{goals}/{opportunities}" or goals > opportunities or seconds >= 60:
            raise ValueError(f"NHL PP sources disagree for {game_id}")
        values.append((goals, opportunities, minutes * 60 + seconds))
    return tuple(values)


def _history(before, teams, season):
    archive = _archive()
    baseline = archive["games"] if archive["season"] == season else []
    cutoff = date.fromisoformat(archive["through"]) if baseline else date.min
    before_day = before.isoformat()
    required = set(teams)
    games = {
        row[0]: row for row in baseline
        if row[1] < before_day and required.intersection(row[2:4])
    }
    if before <= cutoff + timedelta(days=1):
        return games.values()

    def team_schedule(team):
        entries = _schedule(team, season)
        regular = [g for g in entries if g["season"] == season and g["gameType"] == 2]
        if not regular:
            raise ValueError(f"No NHL regular-season schedule for {team}")
        expected = set()
        for game in regular:
            game_day = date.fromisoformat(game["gameDate"])
            if game_day >= before or game.get("gameScheduleState") in {"PPD", "CNCL"}:
                continue
            if game["gameState"] not in FINAL:
                raise ValueError(f"Prior NHL game {game['id']} has no final result")
            away, home = (game[side]["abbrev"] for side in ("awayTeam", "homeTeam"))
            if team not in (away, home):
                raise ValueError(f"Unexpected team in {team} schedule")
            expected.add((game["id"], game["gameDate"], away, home))
        return expected

    with ThreadPoolExecutor(max_workers=8) as pool:
        scheduled = set().union(*pool.map(team_schedule, teams))
        if len({row[0] for row in scheduled}) != len(scheduled):
            raise ValueError("Conflicting NHL schedule entries")
        archived = {tuple(row[:4]) for row in games.values()}
        expected_archive = {row for row in scheduled if row[1] <= cutoff.isoformat()}
        if archived != expected_archive:
            raise ValueError("Verified PK archive does not match the NHL schedule")
        missing = sorted(scheduled - archived)

        def collect(row):
            return (*row, *_game(row[0], season))

        games.update((row[0], row) for row in pool.map(collect, missing))
    return games.values()


def gamecenter_context(before_day, teams):
    """Return observed official inputs for the display, with no tracker writes."""
    before = date.fromisoformat(before_day)
    year = before.year if before.month >= 7 else before.year - 1
    season = year * 10000 + year + 1
    teams = tuple(sorted(set(teams)))
    if not teams or any(not re.fullmatch("[A-Z]{3}", team) for team in teams):
        raise ValueError("Invalid NHL teams for PP recovery")

    pp, pk = [], []
    for game_id, day, away, home, away_pp, home_pp in _history(before, teams, season):
        for code, own, opponent in ((away, away_pp, home_pp), (home, home_pp, away_pp)):
            if code not in teams:
                continue
            identity = dict(gameId=game_id, gameDate=day, teamId=code)
            pp.append(dict(identity, powerPlayGoalsFor=own[0], ppOpportunities=own[1],
                           ppTimeOnIcePerGame=own[2]))
            pk.append(dict(identity, ppGoalsAgainst=opponent[0], timesShorthanded=opponent[1],
                           pkTimeOnIcePerGame=opponent[2]))
    if not pp:
        return {}
    return official_context(before_day, {"powerplay": pd.DataFrame(pp), "penaltykill": pd.DataFrame(pk)},
                            {team: team for team in teams})

