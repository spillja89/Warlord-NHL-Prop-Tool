"""Read saved H2 matches only. No rule replay, market lookup or grade writes."""
from datetime import date, datetime
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import pandas as pd

_CT = ZoneInfo("America/Chicago")
_VERSION = "h2-20261231-v1"
_MARKETS = {"Goal", "Assists", "Points", "SOG", "PPP"}
_FIELDS = set(("Date Game_ID Player_ID StartTimeUTC Odds_Checked_UTC H2_Version "
               "H2_UTC H2_Matches Frozen_At_UTC Grade_Status Resolved_Game_ID "
               "Resolved_Player_ID Odds_Name_Ambiguous Lineup_Status").split())
_FIELDS.update("Actual_" + m for m in _MARKETS)


@lru_cache(maxsize=128)
def _rows(path, stamp, size):
    # Read only the narrow grading columns. Invalidate when a file is replaced.
    return pd.read_csv(path, usecols=_FIELDS.__contains__, dtype=str,
                       keep_default_na=False, encoding="utf-8-sig").to_dict("records")


def _integer(value):
    # Graded CSVs often serialize integer IDs as 8479359.0.
    raw = str(value).strip()
    if re.fullmatch(r"[0-9]{1,15}(?:\.0+)?", raw):
        return int(raw.split(".")[0])


def _capture(row, day):
    if row["Date"] != day or row["H2_Version"] != _VERSION:
        raise ValueError
    gid, pid = _integer(row["Game_ID"]), _integer(row["Player_ID"])
    if not gid or not pid:
        raise ValueError
    checked, stamp, frozen, start = [
        datetime.fromisoformat(row[k].replace("Z", "+00:00"))
        for k in ("Odds_Checked_UTC", "H2_UTC", "Frozen_At_UTC", "StartTimeUTC")]
    if (not all(x.tzinfo for x in (checked, stamp, frozen, start))
            or not checked <= stamp <= frozen < start
            or stamp.astimezone(_CT).date().isoformat() != day
            or start.astimezone(_CT).date().isoformat() != day):
        raise ValueError
    tags = json.loads(row["H2_Matches"])
    if not isinstance(tags, list) or (tags and (
            row.get("Odds_Name_Ambiguous", "").strip().lower() in {"1", "1.0", "true", "yes"}
            or row.get("Lineup_Status", "").strip().lower() == "not dressed")):
        raise ValueError
    return gid, pid, tags


def _quote(tag, catalog):
    if not isinstance(tag, list) or len(tag) != 5:
        raise ValueError
    name, market, line, price, book = tag
    if (not isinstance(name, str) or market not in _MARKETS
            or type(line) not in (float, int) or catalog.get(name) != (market, line)
            or type(price) not in (int, float) or not math.isfinite(price) or abs(price) < 100
            or not isinstance(book, str) or book.strip().lower() in {"", "nan", "none", "null"}):
        raise ValueError
    return name, market, line, price, book.strip()


@lru_cache(maxsize=128)
def _published_rows(path, digest, fetch):
    raw = path.read_bytes() if path.is_file() else b""
    if sha256(raw).hexdigest() != digest:
        raw = fetch(path.name, digest) if fetch else None
    if not raw or sha256(raw).hexdigest() != digest:
        raise ValueError("Unverified grade")
    return pd.read_csv(BytesIO(raw), usecols=_FIELDS.__contains__, dtype=str,
                       keep_default_na=False, encoding="utf-8-sig").to_dict("records")


def read_forward(day, rules, directory=Path("output/graded"), *, manifest=None, fetch=None):
    """Return per-rule metrics, captured slate dates and warnings. BE and ROI are fractions."""
    catalog = {r["name"]: (r["market"], r["line"]) for r in rules}
    plays, dates, issues = {}, [], []
    if len(catalog) != len(rules):
        return {}, [], ["Duplicate H2 move names"]
    cutoff = date.fromisoformat(day).isoformat()
    if manifest is None:
        files = sorted(Path(directory).glob("tracker_????-??-??_GRADED.csv"))
    else:
        files = [Path(directory) / f"tracker_{d}_GRADED.csv"
                 for d in sorted(manifest) if re.fullmatch(r"\d{4}-\d{2}-\d{2}", d)]
    for path in files:
        slate = path.name[8:18]
        if not "2027-01-01" <= slate < cutoff:
            continue
        try:
            if manifest is not None:
                rows = _published_rows(path, manifest[slate], fetch)
            else:
                stat = path.stat()
                rows = _rows(path, stat.st_mtime_ns, stat.st_size)
        except (OSError, ValueError, UnicodeError):
            issues.append(f"{slate} unreadable grades")
            continue
        captured = False
        warnings = set()
        for row in rows:
            try:
                game, pid, tags = _capture(row, slate)
            except (KeyError, ValueError, TypeError, OverflowError, RecursionError):
                warnings.add("missing or invalid capture")
                continue
            if not tags:
                captured = True
            for tag in tags:
                try:
                    name, market, line, price, book = _quote(tag, catalog)
                except (TypeError, ValueError, OverflowError):
                    warnings.add("invalid match")
                    continue
                captured = True
                actual = None
                if row.get("Grade_Status") == "FINAL":
                    if (_integer(row.get("Resolved_Game_ID")) == game
                            and _integer(row.get("Resolved_Player_ID")) == pid):
                        actual = _integer(row.get("Actual_" + market))
                    if actual is None:
                        warnings.add("unresolved final")
                key = name, game, pid
                item = slate, price, book, line, actual
                if key in plays and plays[key] != item:
                    warnings.add("conflicting duplicate")
                    item = None
                plays[key] = item
        if captured:
            dates.append(slate)
        else:
            warnings = {"no valid H2 captures"}
        issues.extend(f"{slate} {warning}" for warning in sorted(warnings))

    metrics = {}
    for name in catalog:
        players, games = set(), set()
        n = hits = pending = 0
        units = be = 0.0
        for (move, game, pid), item in plays.items():
            if name != move:
                continue
            if item is None or item[-1] is None:
                pending += 1
                continue
            _, price, _, line, actual = item
            profit = price / 100 if price > 0 else -100 / price
            n += 1
            hits += actual > line
            units += profit if actual > line else -1
            be += 1 / (1 + profit)
            players.add(pid)
            games.add(game)
        metrics[name] = dict(n=n, hits=hits, players=len(players), games=len(games),
                             units=units, be=be / n if n else None,
                             roi=units / n if n else None, pending=pending)
    return metrics, dates, issues
