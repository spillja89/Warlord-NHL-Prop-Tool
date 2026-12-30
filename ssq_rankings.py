"""SSQ matchup snapshots. Never read into ticket grading or Warlord scoring."""

from collections import Counter
from datetime import date
from math import isfinite
from urllib.parse import urlparse
from zoneinfo import ZoneInfo
import re

from ssq_grading import _utc

CT = ZoneInfo("America/Chicago")
MIN_RANK_GAMES = 10
PROPS = {
    ("Points", 0.5): "Points 0.5",
    ("Points", 1.5): "Points 1.5",
    ("Assists", 0.5): "Assists 0.5",
    ("Goal", 0.5): "Goals 0.5",
    ("SOG", 2.5): "SOG 2.5",
    ("PPP", 0.5): "PPP 0.5",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def safe_url(value):
    u = urlparse(value)
    return u.scheme == "https" and u.hostname and not u.username and not any(c.isspace() for c in value)


def breakeven(odds):
    require(type(odds) is int and 100 <= abs(odds) <= 100000, "Invalid American price")
    return round(100 / (1 + (odds / 100 if odds > 0 else 100 / abs(odds))), 3)


def mark_tickets(slate, tickets):
    """Only actual frozen singles can supply the read-only badge."""
    locked = {
        (leg["game_id"], leg["player_id"], PROPS.get((leg["market"], leg["line"])))
        for ticket in tickets
        if ticket["date"] == slate["date"]
        and len(ticket["legs"]) == 1
        and ticket.get("status") != "INVALID"
        for leg in ticket["legs"]
    }
    for row in slate["rows"]:
        row["locked"] = (row["game_id"], row["id"], row["prop"]) in locked


def pack(slate):
    """Store the same matchup and player tables just once across markets."""
    tables, indexes, rows = [], {}, []
    for original in slate["rows"]:
        row = original.copy()
        for field in ("matchup", "player_rows", "sources"):
            table = row.pop(field)
            key = tuple(map(tuple, table))
            if key not in indexes:
                indexes[key] = len(tables)
                tables.append(table)
            row[field] = indexes[key]
        rows.append(row)
    return dict(slate, tables=tables, rows=rows)


def _check_form(row):
    forms = row["forms"]
    require(all(len(f) == 4 for f in forms), "Missing history")
    if "sample_games" not in row:
        # Original full-history snapshots carry four rows and no sample marker.
        require(len(forms) == 4, "Missing history")
        return
    gp = row["sample_games"]
    require(type(gp) is int and MIN_RANK_GAMES <= gp < 20, "Invalid small sample")
    require([f[0] for f in forms] == ["L5", "L10", "Season"], "Invalid small-sample windows")
    prior_hits = prior_gp = 0
    for (_, record, rate, _), size in zip(forms, (5, 10, gp)):
        hits, games = map(int, record.split("/"))
        require(
            games == size and 0 <= hits - prior_hits <= games - prior_gp
            and rate == f"{100 * hits / games:.1f}%",
            "Inconsistent small-sample record",
        )
        prior_hits, prior_gp = hits, games


def unpack(doc, day, published=None):
    """Fail closed on mismatched dates, late ranks, invalid prices or duplicate props."""
    cutoff = date.fromisoformat(day)
    scan, when = _utc(doc["observed"]), _utc(doc["created"])
    require(scan <= _utc(doc["roles_observed"]) <= when, "Wrong lineup date")
    require(
        doc["schema"] == 1
        and doc["date"] == day
        and scan <= when
        and scan.astimezone(CT).date() == when.astimezone(CT).date() == cutoff
        and doc["props"] == list(PROPS.values())
        and doc["method"],
        "Wrong SSQ snapshot",
    )
    stamp = _utc(published) if published else when
    require(stamp >= when, "Publication precedes research")
    games = {g["game"]: g for g in doc["games"]}
    require(len(games) == len(doc["games"]) and games, "Ambiguous slate")
    rows, counts, by_game, seen = [], Counter(), Counter(), set()
    for rank, original in enumerate(doc["rows"], 1):
        row = original.copy()
        prop, game = row["prop"], row["game"]
        fixture = games[game]
        identity = (row["game_id"], row["id"], prop)
        require(
            prop in doc["props"]
            and identity not in seen
            and type(row["id"]) is int
            and row["id"] > 0
            and re.fullmatch("[A-Z]{3}@[A-Z]{3}", game)
            and row["team"] in game.split("@")
            and fixture["game_id"] == row["game_id"]
            and fixture["state"] == "priced"
            and fixture["start_utc"] == row["start_utc"],
            "Duplicate or mismatched prop",
        )
        seen.add(identity)
        quote, start = _utc(row["observed"]), _utc(row["start_utc"])
        require(
            stamp < start
            and 0 <= (scan - quote).total_seconds() < 540
            and quote.astimezone(CT).date() == start.astimezone(CT).date() == cutoff,
            "Quote or ranking outside this pregame snapshot",
        )
        counts[prop] += 1
        by_game[game, prop] += 1
        require(
            row["rank"] == rank
            and row["prop_rank"] == counts[prop]
            and isfinite(row["score"])
            and 0 <= row["score"] <= (rows[-1]["score"] if rows else 100),
            "Disordered SSQ ranking",
        )
        require(
            row["be"] == breakeven(row["price"])
            and safe_url(row["url"])
            and all(row[k] for k in ("book", "player", "why", "role", "risk", "goalie")),
            "Invalid quote or case",
        )
        for field, width in (("player_rows", 6), ("matchup", 6), ("sources", 2)):
            idx = row[field]
            require(type(idx) is int and 0 <= idx < len(doc["tables"]), "Missing comparison")
            table = doc["tables"][idx]
            require(table and all(len(r) == width for r in table), "Malformed comparison")
            row[field] = table
        require(all(safe_url(u) for _, u in row["sources"]), "Bad source")
        _check_form(row)
        rows.append(row)
    for name, g in games.items():
        require(
            g["ranked"] == sum(by_game[name, p] for p in doc["props"])
            and g["counts"] == {p: by_game[name, p] for p in doc["props"]},
            "Coverage mismatch",
        )
    return {**{k: v for k, v in doc.items() if k != "tables"}, "rows": rows}
