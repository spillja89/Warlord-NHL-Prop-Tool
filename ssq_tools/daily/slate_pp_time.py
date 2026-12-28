"""SSQ all-manpower PP seconds from prior NHL final event summaries only."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path
import re
import threading
import time

from bs4 import BeautifulSoup
import requests

try:
    from .slate_roles import NAMES, _norm
except ImportError:
    from slate_roles import NAMES, _norm

_TEAMS = {_norm(name): team for team, name in NAMES.items()}
_PERIODS = {"L5": (0, 5), "prior5": (5, 10), "L10": (0, 10)}


def _seconds(clock):
    if not re.fullmatch(r"\d{1,3}:[0-5]\d", clock):
        raise ValueError("Invalid or absent TOI")
    return int(clock[:-3]) * 60 + int(clock[-2:])


def _url(gid):
    yr = gid // 1000000
    return f"https://www.nhl.com/scores/htmlreports/{yr}{yr+1}/ES{gid % 1000000:06d}.HTM"


def _parse(raw, gid, played):
    """Verify source identity and TOI column headers before interpreting any times."""
    soup = BeautifulSoup(raw, "html.parser")
    heading = played.strftime("%A, %B %d, %Y")
    labels = set(soup.stripped_strings)
    if (
        not {"Event Summary", f"Game {gid % 10000:04d}", "Final"} <= labels
        or not {heading, heading.replace(" 0", " ")} & labels
    ):
        raise ValueError("Unverified final, game number or date")
    clubs, by_name = [], defaultdict(list)
    for table in soup.select("table"):
        rows = table.find_all("tr", recursive=False)
        team = None
        for i, row in enumerate(rows):
            columns = row.find_all("td", recursive=False)
            if len(columns) < 15:
                continue
            cells_ = [td.get_text(" ", strip=True) for td in columns]
            if cells_[1:8] == ["G", "A", "P", "+/-", "PN", "PIM", "TOI"]:
                head = rows[i + 1].find_all("td", recursive=False) if i + 1 < len(rows) else []
                if [td.get_text(strip=True) for td in head] != ["TOT", "SHF", "AVG", "PP", "SH", "EV"]:
                    raise ValueError("Unexpected PP time columns")
                team = _TEAMS.get(_norm(cells_[0]))
                if not team or team in clubs:
                    raise ValueError("Ambiguous team")
                clubs.append(team)
                continue
            if not team or cells_[1] not in ("C", "L", "R", "D", "F", "LW", "RW"):
                continue
            last, comma, first = cells_[2].partition(",")
            if not comma or not first.strip():
                continue
            try:
                total, pp, sh, ev = map(_seconds, (cells_[9], *cells_[12:15]))
                if total != pp + sh + ev:
                    continue
            except ValueError:
                continue
            by_name[team, _norm(first + " " + last)].append((total, pp))
    if len(clubs) != 2 or not all(any(t == c for t, _ in by_name) for c in clubs):
        raise ValueError("Missing team summary")
    return tuple(clubs), by_name


def _key(g, cutoff):
    played = date.fromisoformat(g["gameDate"])
    gid = int(g["gameId"])
    if (
        played >= cutoff
        or gid // 10000 != (cutoff.year - int(cutoff.month < 7)) * 100 + 2
        or played.year - int(played.month < 7) != gid // 1000000
        or g["homeRoadFlag"] not in ("H", "R")
    ):
        raise ValueError("Expected prior regular-season game")
    sides = (g["teamAbbrev"], g["opponentAbbrev"])
    return gid, played, sides if g["homeRoadFlag"] == "R" else sides[::-1]


def collect(day, players, cache=None):
    """Return per-appearance all-strength PP seconds for each complete window.

    An optional private cache directory reuses verified game reports across dates.
    Missing reports and partial ice times are never interpreted as zero.
    """
    cutoff = date.fromisoformat(day)
    out, scans, errors = {}, {}, []
    if cache is not None:
        cache = Path(cache)
        cache.mkdir(parents=True, exist_ok=True)
    for pid, player in players.items():
        try:
            games = player["games"][:10]
            keys = [_key(g, cutoff) for g in games]
            dates = [k[1] for k in keys]
            if (
                int(pid) != player["id"]
                or not player["name"]
                or len(games) < 5
                or dates != sorted(set(dates), reverse=True)
                or len({k[0] for k in keys}) != len(keys)
            ):
                raise ValueError("Invalid player or insufficient distinct games")
            scans[str(pid)] = (player, list(zip(games, keys)))
        except (ValueError, KeyError, TypeError) as exc:
            errors.append(f"{pid}: {exc}")

    stopped, throttle = threading.Event(), threading.Lock()
    last = [0.0]

    def get(key):
        gid, played, sides = key
        path = cache / f"ES{gid}.htm" if cache else None
        try:
            cached = path and path.is_file()
            if cached:
                raw = path.read_bytes()
            else:
                with throttle:
                    time.sleep(max(0.0, 0.25 - (time.monotonic() - last[0])))
                    if stopped.is_set():
                        return None
                    last[0] = time.monotonic()
                url = _url(gid)
                response = requests.get(url, timeout=(3, 6))
                if response.status_code == 429:
                    stopped.set()
                    raise ValueError("Rate limit reached, stopped further requests")
                response.raise_for_status()
                if response.url != url:
                    raise ValueError("Unexpected redirect")
                raw = response.content
            clubs, by_name = _parse(raw, gid, played)
            if clubs != sides:
                raise ValueError("Wrong visiting or home team")
            if path and not cached:
                try:
                    with path.open("xb") as f:
                        f.write(raw)
                except OSError as exc:
                    errors.append(f"{gid}: cache {exc}")
            return by_name
        except (ValueError, OSError, requests.RequestException) as exc:
            errors.append(f"{gid}: {str(exc)[:105]}")
            return None

    # Prioritize the most recent five for everyone. Request each game only once.
    unique = {}
    for index in range(10):
        for _, pairs in scans.values():
            if index < len(pairs):
                key = pairs[index][1]
                unique.setdefault(key[0], key)
    with ThreadPoolExecutor(max_workers=3) as pool:
        reports = dict(zip(unique.values(), pool.map(get, unique.values())))
    for pid, (player, pairs) in scans.items():
        values, urls = [], []
        for game, key in pairs:
            index = reports.get(key)
            matches = (index or {}).get((game["teamAbbrev"], _norm(player["name"])), [])
            try:
                ((total, pp),) = matches
                if total != _seconds(game["toi"]):
                    raise ValueError("TOI mismatch")
            except (ValueError, TypeError, KeyError):
                if index:
                    errors.append(f"{pid}/{key[0]}: could not verify player and TOI")
                values.append(None)
                continue
            values.append(pp)
            urls.append(_url(key[0]))
        entry = dict(url=urls[0] if urls else None, urls=urls)
        for window, (begin, end) in _PERIODS.items():
            sample = values[begin:end]
            entry[window] = (
                sum(sample) / len(sample) if len(sample) == end - begin and None not in sample else None
            )
        out[pid] = entry
    return dict(
        date=day,
        observed=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        players=out,
        errors=sorted(errors),
    )
