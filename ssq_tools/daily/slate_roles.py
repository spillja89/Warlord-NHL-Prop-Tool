"""Read-only, pregame SSQ lineup context. Never infer a scratch from absence."""

import csv
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
import re
import unicodedata
from zoneinfo import ZoneInfo

import requests
from bs4 import BeautifulSoup

CT, ET = ZoneInfo("America/Chicago"), ZoneInfo("America/New_York")
WIRE = "https://www.rotowire.com/hockey/nhl-lineups.php"
NAMES = dict(line.split(" ", 1) for line in """ANA Anaheim Ducks
BOS Boston Bruins
BUF Buffalo Sabres
CAR Carolina Hurricanes
CBJ Columbus Blue Jackets
CGY Calgary Flames
CHI Chicago Blackhawks
COL Colorado Avalanche
DAL Dallas Stars
DET Detroit Red Wings
EDM Edmonton Oilers
FLA Florida Panthers
LAK Los Angeles Kings
MIN Minnesota Wild
MTL Montreal Canadiens
NJD New Jersey Devils
NSH Nashville Predators
NYI New York Islanders
NYR New York Rangers
OTT Ottawa Senators
PHI Philadelphia Flyers
PIT Pittsburgh Penguins
SEA Seattle Kraken
SJS San Jose Sharks
STL St. Louis Blues
TBL Tampa Bay Lightning
TOR Toronto Maple Leafs
UTA Utah Mammoth
VAN Vancouver Canucks
VGK Vegas Golden Knights
WPG Winnipeg Jets
WSH Washington Capitals""".splitlines())


def _now():
    return datetime.now(timezone.utc).replace(microsecond=0)


def _norm(name):
    raw = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub("[^a-z0-9]", "", raw.lower())


def _slug(team):
    return NAMES[team].lower().replace(".", "").replace(" ", "-")


def _text(tag):
    return " ".join(tag.get_text(" ", strip=True).split()) if tag else ""


def _read(url):
    response = requests.get(url, timeout=(3, 7))
    response.raise_for_status()
    if response.url.rstrip("/") != url.rstrip("/"):
        raise ValueError("Unexpected redirect")
    if url.endswith(".csv"):
        return list(csv.DictReader(response.content.decode("utf-8-sig").splitlines()))
    return BeautifulSoup(response.content, "html.parser")


def _wire(soup, day):
    stamp = day.strftime("%B %d, %Y").replace(" 0", " ")
    if not _text(soup.select_one(".page-title__secondary")).startswith("Starting NHL lineups for " + stamp):
        raise ValueError("Wrong lineup date")
    cards = {}
    for box in soup.select(".lineup.is-nhl:not(.has-started)"):
        teams = [_text(x) for x in box.select(".lineup__abbr")]
        if len(teams) == 2:
            k = ("@".join(teams), _text(box.select_one(".lineup__time")))
            cards[k] = box if k not in cards else None
    return cards


def _wire_team(box, side):
    lineup = box.select_one(".lineup__list.is-" + side)
    if not lineup:
        raise ValueError("No team lineup")
    players = defaultdict(dict)
    kind = ""
    for item in lineup.select("li"):
        if "lineup__title" in item.get("class", []):
            kind = _text(item)
        elif "lineup__player" in item.get("class", []):
            link = item.select_one("a[title]")
            if not link:
                continue
            entry = players[_norm(link["title"])]
            injury = _text(item.select_one(".lineup__inj")).upper()
            if kind == "INJURIES" or injury:
                entry["status"] = (
                    "Injured" if injury.startswith("IR") or injury in ("OUT", "O") else "Questionable"
                )
            if kind in ("POWER PLAY #1", "POWER PLAY #2"):
                entry.setdefault("unit", "PP" + kind[-1])
    tag = lineup.select_one(".lineup__player-highlight")
    link = tag.select_one("a[href]") if tag else None
    if not link:
        return players, None
    status = (
        "Confirmed"
        if _text(tag).endswith(" Confirmed")
        else "Projected" if _text(tag).endswith(" Expected") else None
    )
    # The display name can be abbreviated. Require a unique full NHL roster match.
    full = re.fullmatch(r"/hockey/player/([a-z0-9-]+)-[0-9]+", link["href"])
    return players, (_norm(full[1] if full else _text(link)), status, _text(link)) if status else None


def _nhl(soup, day, teams):
    label = [
        dict(DET="Red Wings", VGK="Golden Knights", TOR="Maple Leafs", CBJ="Blue Jackets").get(
            t, NAMES[t].split()[-1]
        )
        for t in teams
    ]
    head = _text(soup.h1).lower()
    if (
        not soup.time
        or soup.time.get("datetime", "")[:10] != day.isoformat()
        or not head.endswith("projected lineups")
    ):
        raise ValueError("Wrong NHL preview")
    players = {t: {} for t in teams}
    team = None
    seen = []
    for p in soup.select("p"):
        line = _text(p)
        if line.lower().endswith(" projected lineup"):
            match = [t for t, name in zip(teams, label) if line.lower().startswith(name.lower() + " ")]
            if not match:
                raise ValueError("Wrong team")
            (team,) = match
            seen.append(team)
            number = {"L": 0, "D": 0}
        elif team and line.startswith(("Scratched:", "Injured:")):
            status = "Scratch" if line.startswith("Scratched:") else "Injured"
            for name in re.sub(r"\([^)]*\)", "", line.split(":", 1)[1]).split(","):
                players[team][_norm(name)] = {"status": status}
        elif team and line.lower().startswith("status report"):
            break
        elif team and " -- " in line:
            names = line.split(" -- ")
            if len(names) not in (2, 3):
                continue
            kind = "L" if len(names) == 3 else "D"
            number[kind] += 1
            for name in names:
                players[team][_norm(name)] = {"line": kind + str(number[kind])}
    if seen != list(teams):
        raise ValueError("Incomplete or mismatched NHL preview")
    return players


def _projected(soup, team, opponent, start):
    stamp = start.strftime("%b %d").replace(" 0", " ")
    clock = start.strftime("%I:%M %p ET").lstrip("0")
    title = _text(soup.h1)
    summary = _text(soup).split("Forward lines")[0]
    if (
        _norm(title) != _norm(NAMES[team] + " Lines")
        or f"Updated {stamp}, {start.year}" not in summary
        or f"{stamp}, {clock}" not in summary
        or _norm(NAMES[opponent]) not in _norm(summary)
    ):
        raise ValueError("Wrong team, opponent or lineup date")
    players = defaultdict(dict)
    for li in soup.select(".projected-unit li[data-projected]"):
        key = _text(li.select_one(".chip")).replace(" ", "")
        if re.fullmatch(r"L[1-4]|D[1-3]|PP[12]", key):
            for name in li.select(".player-name"):
                players[_norm(_text(name))].setdefault("unit" if key.startswith("PP") else "line", key)
    if not players:
        raise ValueError("No projected lines")
    return players


def _goalie_tables(soup, year):
    if not _text(soup.h1).startswith(f"{year}-{str(year+1)[2:]} NHL Goalie Statistics"):
        raise ValueError("Mismatched season")
    out = defaultdict(list)
    for tr in soup.select("table#goalie_stats tr"):
        row = {td["data-stat"]: _text(td) for td in tr.select("td[data-stat]")}
        if row.get("name_display"):
            t = row["team_name_abbr"]
            out["VGK" if t == "VEG" else t, _norm(row["name_display"])].append(row)
    return out


def _stats(state, table, mp, year, team, url, mp_url):
    key, status, listed = state
    # Require an exact normalized name and club. Do not attach aggregate or old-team rows.
    rows = table.get((team, key), [])
    matched = [
        r
        for r in mp
        if r.get("season") == str(year)
        and r.get("situation") == "all"
        and r.get("team") == team
        and _norm(r["name"]) == key
    ]
    out = dict(name=listed, status=status, url=WIRE)
    if len(rows) == 1:
        (r,) = rows
        gp, sv, gaa = int(r["goalie_games"]), float(r["save_pct_goalie"]), float(r["goals_against_avg"])
        if gp > 0 and 0 <= sv <= 1 and 0 <= gaa < 100:
            out.update(name=r["name_display"], gp=gp, sv=sv, gaa=gaa, stats_url=url)
    if len(matched) == 1:
        (m,) = matched
        gp = int(m["games_played"])
        gsax = round(float(m["xGoals"]) - float(m["goals"]), 2)
        if gp > 0 and gp == out.get("gp", gp) and -500 < gsax < 500:
            out.update(name=m["name"], id=int(m["playerId"]), gp=gp, gsax=gsax, gsax_url=mp_url)
    return out


def collect(day, coverage):
    """Map official IDs to projections for this morning's priced, still-open games only."""
    d = date.fromisoformat(day)
    if coverage["date"] != day or _now().astimezone(CT).date() != d:
        raise ValueError("Expected current Chicago coverage")
    season = d.year - int(d.month < 7)
    errors, players, goalies = [], {}, {}
    data = dict(date=day, players=players, goalies=goalies, errors=errors)
    offers, starts, names = {}, {}, defaultdict(set)
    for o in coverage["offers"]:
        team, game, pid = o["team"], o["game"], str(o["id"])
        schedule = coverage["games"].get(str(o["game_id"]), coverage["games"].get(o["game_id"], {}))
        start = datetime.fromisoformat(o["start_utc"])
        if (
            schedule.get("game") != game
            or schedule.get("state") != "priced"
            or team not in game.split("@")
            or start.astimezone(CT).date() != d
            or start <= _now()
        ):
            continue
        names[team, _norm(o["name"])].add(pid)
        offers[pid] = o
        starts[game] = start

    def safe(key, fn, *args):
        try:
            return fn(*args)
        except (
            ValueError,
            TypeError,
            AttributeError,
            IndexError,
            KeyError,
            requests.RequestException,
        ) as exc:
            errors.append(f"{key}: {str(exc)[:110]}")
            return None

    def fetch(urls):
        with ThreadPoolExecutor(max_workers=5) as pool:
            return dict(zip(urls, pool.map(lambda u: safe(u, _read, u), urls)))

    teams = {t for pair in starts for t in pair.split("@") if t in NAMES}
    previews = {
        game: "https://www.nhl.com/news/"
        + "-".join(_slug(t) for t in game.split("@"))
        + f"-game-preview-{d.strftime('%B').lower()}-{d.day}-{d.year}"
        for game in starts
        if all(t in NAMES for t in game.split("@"))
    }
    stats_url = f"https://www.hockey-reference.com/leagues/NHL_{season+1}_goalies.html"
    mp_url = f"https://moneypuck.com/moneypuck/playerData/seasonSummary/{season}/regular/goalies.csv"
    sources = fetch([WIRE, *previews.values(), stats_url, mp_url]) if starts else {}
    table = safe(stats_url, _goalie_tables, sources[stats_url], season) if sources.get(stats_url) else {}
    cards = safe(WIRE, _wire, sources[WIRE], d) if sources.get(WIRE) else {}
    official, wire, backup = {}, {}, {}
    for game, start in starts.items():
        sides = game.split("@")
        url = previews.get(game)
        if sources.get(url):
            official.update(safe(game, _nhl, sources[url], d, sides) or {})
        clock = start.astimezone(ET).strftime("%I:%M %p ET").lstrip("0")
        box = (cards or {}).get((game, clock))
        if not box:
            errors.append(f"{game}: Missing RotoWire lineup")
        for team, side in zip(sides, ("visit", "home")):
            goalies[team] = dict(name=None, status="Unknown", sv=None, gaa=None, gsax=None, url=None)
            role, goalie = (safe(team, _wire_team, box, side) if box else None) or ({}, None)
            wire[team] = role
            if goalie:
                goalies[team].update(name=goalie[2], status=goalie[1], url=WIRE)
                goalies[team].update(
                    safe(
                        team,
                        _stats,
                        goalie,
                        table or {},
                        sources.get(mp_url) or [],
                        season,
                        team,
                        stats_url,
                        mp_url,
                    )
                    or {}
                )
            if team in teams and (not official.get(team) or not role):
                backup[team] = f"https://linecombos.com/lines/{_slug(team)}"
    more = fetch(list(backup.values()))
    projected = {}
    for game, start in starts.items():
        for team in game.split("@"):
            (other,) = [x for x in game.split("@") if x != team]
            lines = more.get(backup.get(team))
            if lines:
                projected[team] = safe(team, _projected, lines, team, other, start.astimezone(ET)) or {}
    observed = _now()
    for pid, o in offers.items():
        team, key, game = o["team"], _norm(o["name"]), o["game"]
        entry = dict(name=o["name"], team=team, line=None, unit=None, status="Unknown", url=None)
        players[pid] = entry
        if len(names[team, key]) != 1 or observed >= starts[game]:
            errors.append(f"{pid}: Ambiguous name or game started")
            continue
        nhl = official.get(team, {}).get(key, {})
        rw = wire.get(team, {}).get(key, {})
        prior = projected.get(team, {}).get(key, {})
        # A missing name is never a scratch. Do not restore an absent skater from last game's lines.
        line = nhl.get("line") if official.get(team) else prior.get("line")
        unit = rw.get("unit") if wire.get(team) else prior.get("unit")
        line_url = previews.get(game) if nhl else backup.get(team) if line else None
        unit_url = WIRE if rw else backup.get(team) if unit else None
        status = next(
            (
                flag
                for flag in ("Scratch", "Injured", "Questionable")
                if flag in (nhl.get("status"), rw.get("status"))
            ),
            "Projected" if line or unit else "Unknown",
        )
        if status in ("Injured", "Scratch"):
            line = unit = None
        entry.update(
            line=line,
            unit=unit,
            line_url=line_url,
            unit_url=unit_url,
            status=status,
            url=line_url if nhl.get("status") else unit_url or line_url,
        )
    return dict(data, observed=observed.isoformat())
