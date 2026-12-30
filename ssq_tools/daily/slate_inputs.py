"""Collect SSQ research once from a dated coverage snapshot. Never publish or grade."""

import argparse
import csv
import hashlib
import io
import json
import math
import sys
import time
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from zipfile import BadZipFile, ZipFile
from zoneinfo import ZoneInfo

import requests

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]
from ssq_rankings import MIN_RANK_GAMES
from today import windows as w

CT = ZoneInfo("America/Chicago")
BASELINE = HERE.parents[1] / "pp-pk-recovery-2026-12-18/candidate/pp_official_game_history.json"
BASE_SHA = "a54fda4fa30bf83538a7228e408383886318eca46adb8e994c3ec19c41cabbb9"
SKATER = dict(
    sec="icetime",
    ixG="I_F_xGoals",
    SOG="I_F_shotsOnGoal",
    attempts="I_F_shotAttempts",
    unblocked="I_F_unblockedShotAttempts",
    G="I_F_goals",
    primary="I_F_primaryAssists",
    secondary="I_F_secondaryAssists",
    P="I_F_points",
    onIce_xGF="OnIce_F_xGoals",
    onIce_GF="OnIce_F_goals",
)
CLUB = dict(
    sec="iceTime",
    SF="shotsOnGoalFor",
    SA="shotsOnGoalAgainst",
    GF="goalsFor",
    GA="goalsAgainst",
    xGF="xGoalsFor",
    xGA="xGoalsAgainst",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class NHLClient:
    """One shared budget for schedule, roster, skater and right-rail requests."""

    def __init__(self):
        self.gate = Lock()
        self.next_at = 0
        self.interval = 1 / 1.5
        self.stop = False
        self.http = requests.Session()

    @staticmethod
    def wait_for(response):
        retry = response.headers.get("Retry-After", "")
        if retry.isdigit():
            return max(2, int(retry))
        try:
            return max(2, (parsedate_to_datetime(retry) - w.now()).total_seconds())
        except (ValueError, TypeError, OverflowError):
            return 30

    def read(self, url):
        # Hold the same gate through the response so no other worker can
        # start while a rate-limit reply is in flight or its timer is active.
        with self.gate:
            if self.stop:
                raise ValueError("NHL access paused after rate limiting")
            for attempt in range(2):
                delay = self.next_at - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                self.next_at = time.monotonic() + self.interval
                response = self.http.get(url, timeout=(5, 12))
                if response.status_code != 429:
                    response.raise_for_status()
                    return response.json()
                wait = self.wait_for(response)
                self.interval = 1.1
                self.next_at = time.monotonic() + wait + 1
                if attempt or wait > 90:
                    self.stop = True
                    raise ValueError("NHL rate limited, stopped remaining network calls")


_nhl = NHLClient()


def fetch(url):
    return _nhl.read(url)


def gather(tag, keys, fn, gaps):
    """One bad provider response should only affect its own player, game or club."""

    def run(key):
        try:
            return fn(key), None
        except (
            requests.RequestException,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            AttributeError,
            OverflowError,
        ) as exc:
            return None, str(exc)[:180]

    good = {}
    with ThreadPoolExecutor(6) as pool:
        for key, (value, error) in zip(keys, pool.map(run, keys)):
            if error is None:
                good[key] = value
            else:
                gaps.append([f"{tag} {key}", error])
    return good


def history(team, season, day):
    games = []
    for g in fetch(w.NHL + f"club-schedule-season/{team}/{season}")["games"]:
        if g["gameType"] != 2 or g["gameDate"] >= day or g.get("gameScheduleState") in ("CNCL", "PPD"):
            continue
        away, home = (g[k]["abbrev"] for k in ("awayTeam", "homeTeam"))
        w.require(
            g["season"] == season and g["gameState"] in ("OFF", "FINAL") and team in (away, home),
            "Unexpected team, season or unfinished game",
        )
        games.append(
            dict(
                gameDate=g["gameDate"],
                gameId=g["id"],
                teamAbbrev=team,
                opponentAbbrev=home if team == away else away,
                away=away,
                home=home,
            )
        )
    w.require(len({g["gameId"] for g in games}) == len(games), "Duplicate scheduled game")
    return sorted(games, key=lambda g: g["gameDate"], reverse=True)


def roster(team):
    body = fetch(w.NHL + f"roster/{team}/current")
    return {
        x["id"]: x["firstName"]["default"] + " " + x["lastName"]["default"]
        for pos in ("forwards", "defensemen")
        for x in body[pos]
    }


def player(pid, offer, rosters, day, season, raw=None):
    team = offer["team"]
    w.require(rosters.get(team, {}).get(pid) == offer["name"], "Not on current roster or name mismatch")
    url = w.NHL + f"player/{pid}/game-log/{season}/2"
    if raw is None:
        raw = fetch(url)
    w.require((raw["seasonId"], raw["gameTypeId"]) == (season, 2), "Wrong NHL season")
    games = sorted(
        [g for g in raw["gameLog"] if g["gameDate"] < day], key=lambda g: g["gameDate"], reverse=True
    )
    w.require(
        games and len(games) == len({g["gameId"] for g in games}) == len({g["gameDate"] for g in games}),
        "No prior games or duplicate NHL results",
    )
    for g in games:
        date.fromisoformat(g["gameDate"])
        mm, ss = map(int, g["toi"].split(":"))
        w.require(
            str(g["gameId"]).startswith(f"{season // 10000}02")
            and g["points"] == g["goals"] + g["assists"]
            and 0 <= g["powerPlayGoals"] <= g["powerPlayPoints"] <= g["points"]
            and g["powerPlayGoals"] <= g["goals"]
            and g["shots"] >= 0
            and g["homeRoadFlag"] in ("H", "R")
            and mm >= 0
            and 0 <= ss < 60,
            "Invalid NHL player result",
        )
        g["seconds"] = 60 * mm + ss
    away, home = offer["game"].split("@")
    return dict(
        id=pid,
        name=offer["name"],
        team=team,
        game=offer["game"],
        game_id=offer["game_id"],
        start_utc=offer["start_utc"],
        source=url,
        opponent=home if team == away else away,
        venue="R" if team == away else "H",
        games=games,
        form={label: w.metric(rows) for label, rows in w.windows(games)},
    )


def cached_players(day, season, offers, rosters):
    """Accept same-slate logs only after reconciling the NHL source and derived rows."""
    result = {}
    folders = (HERE.parent / f"review-{day}/coverage/solos", HERE.parent / "today" / day)
    for folder in folders:
        try:
            if json.loads((folder / "schedule.json").read_bytes())["currentDate"] != day:
                continue
            saved = json.loads((folder / "players.json").read_bytes())
        except (OSError, KeyError, ValueError, TypeError):
            continue
        for pid, offer in offers.items():
            if pid in result or str(pid) not in saved:
                continue
            try:
                path = folder / f"player_{pid}.json"
                modified = datetime.fromtimestamp(path.stat().st_mtime, CT)
                if not (
                    modified.date().isoformat() == day
                    and modified < datetime.fromisoformat(offer["start_utc"])
                ):
                    continue
                row = player(pid, offer, rosters, day, season, json.loads(path.read_bytes()))
                if all(
                    row[k] == saved[str(pid)][k]
                    for k in ("name", "id", "team", "game_id", "game", "start_utc", "source", "games")
                ):
                    result[pid] = row
            except (OSError, KeyError, ValueError, TypeError, AttributeError):
                continue
    return result


def game_key(g):
    if "away" in g:
        return g["gameId"], g["gameDate"], g["away"], g["home"]
    teams = g["teamAbbrev"], g["opponentAbbrev"]
    return (g["gameId"], g["gameDate"], *(teams if g["homeRoadFlag"] == "R" else teams[::-1]))


def checked_pp(value):
    w.require(
        len(value) == 2 and all(len(pair) == 2 and 0 <= pair[0] <= pair[1] for pair in value),
        "Invalid NHL power play totals",
    )
    return value


def official(season, keys, dest, gaps):
    """Reuse only previously verified finals with matching date, game ID and both clubs."""
    known = {}
    if BASELINE.is_file() and digest(BASELINE) == BASE_SHA:
        base = json.loads(BASELINE.read_bytes())
        if base["season"] == season:
            known = {tuple(row[:4]): [v[:2] for v in row[4:6]] for row in base["games"]}
    # Use earlier official game captures only for the matching ID, date and both clubs.
    for file in sorted((HERE.parent / "today").glob("????-??-??/official_pp_games.json"), reverse=True):
        if keys <= known.keys():
            break
        try:
            if file.parent.name > dest.name:
                continue
            for row in json.loads(file.read_bytes()):
                key = tuple(row[:4])
                if (
                    key in keys
                    and key[1] < file.parent.name
                    and row[6] in ("NHL archive", "NHL right-rail")
                    and str(key[0]).startswith(f"{season // 10000}02")
                ):
                    known.setdefault(key, checked_pp(row[4:6]))
        except (OSError, KeyError, IndexError, TypeError, ValueError):
            continue
    # A season's growing final-game cache keeps the morning run bounded.
    for path in sorted((HERE / "research").glob("????-??-??/run.json"), reverse=True):
        if keys <= known.keys():
            break
        history_file = path.parent / "official_pp_games.json"
        try:
            manifest = json.loads(path.read_bytes())
            if (
                manifest["season"] == season
                and manifest["state"] == "complete"
                and digest(history_file) == manifest["files"][history_file.name]
            ):
                for row in json.loads(history_file.read_bytes()):
                    known.setdefault(tuple(row[:4]), row[4:6])
        except (OSError, KeyError, TypeError, ValueError):
            continue

    def read(key):
        if key in known:
            return checked_pp(known[key])
        data = fetch(w.NHL + f"gamecenter/{key[0]}/right-rail")
        (stat,) = [s for s in data["teamGameStats"] if s["category"] == "powerPlay"]
        return checked_pp([list(map(int, stat[k].split("/"))) for k in ("awayValue", "homeValue")])

    rows = gather("PP", sorted(keys), read, gaps)
    w.write(
        dest / "official_pp_games.json",
        [[*k, *v, "NHL archive" if k in known else "NHL right-rail"] for k, v in rows.items()],
    )
    return rows


def team_special(teams, totals):
    for team, games in teams.items():
        for label, group in w.windows(games):
            if not group or any(game_key(g) not in totals for g in group):
                continue
            for side in ("PP", "PK"):
                pairs = [totals[game_key(g)][(team != g["away"]) ^ (side == "PK")] for g in group]
                goals, opps = map(sum, zip(*pairs))
                n = len(group)
                yield dict(
                    team=team,
                    window=label,
                    side=side,
                    gp=n,
                    first=group[-1]["gameDate"],
                    last=group[0]["gameDate"],
                    goals=goals,
                    opps=opps,
                    opps_pg=w.ratio(opps, n),
                    pct=w.ratio(100 * (goals if side == "PP" else opps - goals), opps),
                    games_1plus=sum(g >= 1 for g, _ in pairs),
                    games_2plus=sum(g >= 2 for g, _ in pairs),
                    zero_chances=sum(o == 0 for _, o in pairs),
                )


def involvement(p, totals, gaps):
    """Use the actual team in each appearance, including games before a trade."""
    for label, group in w.windows(p["games"]):
        form = p["form"][label]
        points = sum(g["powerPlayPoints"] for g in group)
        form.update(ppp_points=points, team_ppg=None, team_pp_scoring_games=None, ppp_involvement_pct=None)
        if any(game_key(g) not in totals for g in group):
            continue
        goals = [totals[game_key(g)][g["homeRoadFlag"] == "H"][0] for g in group]
        if any(g["powerPlayPoints"] > n for g, n in zip(group, goals)):
            gaps.append([f'{p["id"]} {label}', "Power play point exceeds official team goals"])
            continue
        form.update(
            team_ppg=sum(goals),
            team_pp_scoring_games=sum(n > 0 for n in goals),
            ppp_involvement_pct=w.ratio(100 * points, sum(goals)),
        )


def download(source, year, work):
    """Keep the raw feed temporary. No mutation of the daily picks' source caches."""
    url = w.MP_TEAM if source == "teams" else w.MP_SKATER.format(year)
    path = work / source
    with requests.get(url, stream=True, timeout=(6, 55)) as r:
        r.raise_for_status()
        with path.open("xb") as f:
            for block in r.iter_content(1024 * 1024):
                f.write(block)
        return path, dict(
            url=url,
            retrieved=w.now().isoformat(),
            modified=r.headers.get("Last-Modified"),
            sha256=digest(path),
            bytes=path.stat().st_size,
        )


def strength(rows, subjects, day, year, is_player, gaps):
    """Match by game ID, date and teams. Never fill a short window with older games."""
    fields = SKATER if is_player else CLUB
    configs = ("all", "5on5", "5on4") if is_player else ("5on5", "5on4", "4on5")
    prefix = f"{year}02"
    cutoff = day.replace("-", "")
    games = {key: {g["gameId"]: g for g in obj["games"]} for key, obj in subjects.items()}
    values = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        if row["season"] != str(year) or row["gameDate"] >= cutoff or not row["gameId"].startswith(prefix):
            continue
        sid = row["situation"]
        if sid not in configs:
            continue
        try:
            key = int(row["playerId"]) if is_player else row["team"]
            gid = int(row["gameId"])
            g = games.get(key, {}).get(gid)
            if not g:
                continue
            entry = values[key][gid]
            duplicate = sid in entry
            entry[sid] = None
            w.require(not duplicate, "Duplicate strength record")
            w.require(
                (row["gameDate"], row["playerTeam"], row["opposingTeam"])
                == (g["gameDate"].replace("-", ""), g["teamAbbrev"], g["opponentAbbrev"]),
                "Strength identity mismatch",
            )
            v = {k: float(row[col]) for k, col in fields.items()}
            w.require(all(math.isfinite(x) and x >= 0 for x in v.values()), "Invalid strength value")
            if (
                is_player
                and sid == "all"
                and (v["G"], v["SOG"], v["P"], v["primary"] + v["secondary"])
                != (g["goals"], g["shots"], g["points"], g["assists"])
            ):
                gaps.append([f"{key} {gid}", "MP and NHL differ, use official NHL for all hit counts"])
            entry[sid] = v
        except (KeyError, ValueError, TypeError) as e:
            gaps.append(
                [f'MoneyPuck {row.get("playerId", row.get("team"))} {row["gameId"]} {sid}', str(e)[:120]]
            )
    for key, p in subjects.items():
        history = p["games"]
        missing = [gid for gid in games[key] if not all(values[key][gid].get(s) for s in configs)]
        if missing:
            gaps.append(
                [f"{key} strength", f"Missing splits for {len(missing)} games, latest {max(missing)}"]
            )
        info = dict(team=p["team"])
        if is_player:
            info.update(name=p["name"], id=key)
        for summary in w.split_summary(history, values[key], configs):
            yield {**info, **summary}


def splits(path, source, subjects, day, year, gaps):
    if source == "teams":
        with path.open(encoding="utf-8-sig") as f:
            return list(strength(csv.DictReader(f), subjects, day, year, False, gaps))
    with ZipFile(path) as z, z.open(f"{year}.csv") as raw, io.TextIOWrapper(raw, encoding="utf-8-sig") as f:
        return list(strength(csv.DictReader(f), subjects, day, year, True, gaps))


def write_csv(dest, rows, header):
    if rows:
        w.as_csv(dest, rows)
    else:
        dest.write_text(header + "\n", encoding="utf8")


def fixtures(snapshot, slate, day, season, at, gaps):
    live, games, offers, conflict = {}, {}, {}, set()
    for g in slate["games"]:
        if g["gameDate"] != day or g["gameType"] != 2 or g["season"] != season:
            continue
        gid = str(g["id"])
        teams = [g[k]["abbrev"] for k in ("awayTeam", "homeTeam")]
        game = "@".join(teams)
        info = snapshot["games"].get(gid)
        if info is None or info["game"] != game:
            info = dict(game=game, state="unverified", markets={})
            gaps.append([game, "Fixture missing or inconsistent in price coverage"])
        games[gid] = dict(info, start_utc=g["startTimeUTC"], covered_players=0, valid_players=0)
        if (
            g["gameState"] not in ("PRE", "FUT")
            or g["gameScheduleState"] != "OK"
            or datetime.fromisoformat(g["startTimeUTC"]) <= at
            or info["state"] == "closed"
        ):
            games[gid]["state"] = "closed"
        elif info["state"] == "priced":
            live[gid] = teams
        else:
            gaps.append([game, "No verified pregame prices"])
    for gid in snapshot["games"].keys() - games.keys():
        gaps.append([gid, "Outside official regular-season slate"])
    for row in snapshot["offers"]:
        if not isinstance(row, dict):
            gaps.append(["Offer", "Invalid row"])
            continue
        try:
            pid, gid = row["id"], str(row["game_id"])
            game = games[gid]
            w.require(
                gid in live
                and row["team"] in live[gid]
                and row["game"] == game["game"]
                and row["start_utc"] == game["start_utc"]
                and type(pid) is int
                and pid > 0
                and row["name"].strip(),
                "Unverified fixture or closed game",
            )
            previous = offers.setdefault(pid, row)
            if any(row[k] != previous[k] for k in ("game_id", "team", "name")):
                conflict.add(pid)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            gaps.append([f'Offer {row.get("id")}', str(exc)[:130]])
    for pid in conflict:
        offers.pop(pid)
        gaps.append([str(pid), "Conflicting player identity"])
    for row in offers.values():
        games[str(row["game_id"])]["covered_players"] += 1
    return games, offers


def collect(day, coverage, root=None):
    now = w.now()
    w.require(day == now.astimezone(CT).date().isoformat(), "Only today's Central slate can be collected")
    year = int(day[:4]) - (int(day[5:7]) < 7)
    season = year * 10000 + year + 1
    raw = Path(coverage).read_bytes()
    snap = json.loads(raw)
    sha = hashlib.sha256(raw).hexdigest()
    stamp = datetime.fromisoformat(snap["observed"])
    w.require(
        snap["date"] == day == stamp.astimezone(CT).date().isoformat() and stamp.tzinfo and stamp <= now,
        "Wrong date or future coverage",
    )
    root = (Path(root) if root is not None else HERE / "research") / day
    if root.exists():
        run = json.loads((root / "run.json").read_bytes())
        w.require(
            run["state"] == "complete"
            and run["coverage_sha256"] == sha
            and all(digest(root / k) == v for k, v in run["files"].items()),
            "Existing dated research changed or comes from different coverage",
        )
        return run
    gaps = []
    slate = fetch(w.NHL + "score/" + day)
    games, offers = fixtures(snap, slate, day, season, now, gaps)
    clubs = sorted(
        {team for g in games.values() if g["state"] == "priced" for team in g["game"].split("@")}
    )
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as scratch, ThreadPoolExecutor(2) as pool:
        # TemporaryDirectory has restrictive inherited Windows permissions.
        # Only raw, unpublished downloads go there. Results inherit project ACLs.
        stage = root.parent / (".staging-" + uuid.uuid4().hex)
        dest = stage / day
        dest.mkdir(parents=True)
        w.write(dest / "schedule.json", slate)
        sources = dict(
            cutoff_exclusive=day, credit="MoneyPuck.com strength data and official NHL game logs"
        )
        feeds = (
            {k: pool.submit(download, k, year, Path(scratch)) for k in ("teams", "skaters")}
            if offers
            else {}
        )
        teams = gather("Schedule", clubs, lambda t: history(t, season, day), gaps)
        rosters = gather("Roster", sorted({o["team"] for o in offers.values()}), roster, gaps)
        players = cached_players(day, season, offers, rosters)
        sources["cached_player_ids"] = sorted(players)
        players.update(
            gather(
                "Player",
                sorted(offers.keys() - players.keys()),
                lambda i: player(i, offers[i], rosters, day, season),
                gaps,
            )
        )
        w.write(dest / "team_schedules.json", teams)
        keys = {game_key(g) for rows in teams.values() for g in rows}
        keys.update(game_key(g) for p in players.values() for g in p["games"])
        totals = official(season, keys, dest, gaps)
        write_csv(dest / "official_pp.csv", list(team_special(teams, totals)), "team,window,side")
        for pid, p in players.items():
            if len(p["games"]) < MIN_RANK_GAMES:
                gaps.append([str(pid), f'Only {len(p["games"])} prior appearances'])
            involvement(p, totals, gaps)
            games[str(p["game_id"])]["valid_players"] += 1
        w.write(dest / "players.json", players)
        clubs = {t: dict(team=t, games=rows) for t, rows in teams.items()}
        for source, subjects, filename, key in (
            ("teams", clubs, "team_splits.csv", "team"),
            ("skaters", players, "skater_splits.csv", "id"),
        ):
            records = []
            if source in feeds:
                try:
                    path, sources[source] = feeds[source].result()
                    records = splits(path, source, subjects, day, year, gaps)
                except (
                    OSError,
                    BadZipFile,
                    ValueError,
                    IndexError,
                    TypeError,
                    KeyError,
                    csv.Error,
                    requests.RequestException,
                ) as e:
                    gaps.append([source, "Unavailable MoneyPuck feed " + str(e)[:140]])
            write_csv(dest / filename, records, key + ",window,strength")
        end = w.now()
        for game in games.values():
            if datetime.fromisoformat(game["start_utc"]) <= end:
                game["state"] = "closed"
        w.write(dest / "sources.json", {**sources, "generated": end.isoformat()})
        run = dict(
            state="complete",
            day=day,
            season=season,
            started_utc=now.isoformat(),
            finished_utc=end.isoformat(),
            coverage_sha256=sha,
            games=games,
            gaps=gaps,
            covered_players=len(offers),
            valid_players=len(players),
            files={f.name: digest(f) for f in dest.iterdir()},
        )
        w.write(dest / "run.json", run)
        dest.rename(root)
        stage.rmdir()
        return run


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--date", required=True, type=date.fromisoformat)
    ap.add_argument("--coverage", required=True, type=Path)
    ap.add_argument(
        "--root", type=Path, help="Alternate research parent directory for offline or integration tests"
    )
    args = ap.parse_args()
    run = collect(args.date.isoformat(), args.coverage, args.root)
    print(
        run["day"],
        run["valid_players"],
        "of",
        run["covered_players"],
        "skater logs,",
        len(run["gaps"]),
        "diagnostics in",
        (args.root or HERE / "research") / run["day"],
    )
