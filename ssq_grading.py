"""Deterministic, read-only replay of the separate SSQ paper ticket ledger.

Each ticket risks one unit at the quoted American price for the entire ticket.
No inferred parlay prices, no outcome inference from a different prop line and
no mutation of Warlord's frozen or graded rows. Percentages use a 0–100 scale.
"""
from collections import defaultdict
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from math import fsum

CATEGORIES = ("Single", "Longshot", "Parlay")
MARKETS = ("Goal", "Assists", "Points", "PPP", "SOG")


def _integer(raw):
    # CSV IDs and actuals frequently include a trailing ".0".
    try:
        n = Decimal(str(raw))
        if n.is_finite() and n == n.to_integral_value() and n.adjusted() < 16:
            return int(n)
    except (InvalidOperation, ValueError, TypeError):
        pass
    raise ValueError("Expected a whole number")


def _utc(raw):
    when = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    if when.tzinfo is None:
        raise ValueError("Timestamps must include a time zone")
    return when.astimezone(timezone.utc)


def _line(raw):
    n = Decimal(str(raw))
    if not n.is_finite() or n <= 0 or n % 1 != Decimal("0.5"):
        raise ValueError("Expected a positive half line")
    return n


def validate_ticket(ticket):
    """Return None if structurally valid, otherwise an actionable reason."""
    if not isinstance(ticket, dict):
        return "Missing ticket"
    try:
        if not str(ticket.get("id") or "").strip():
            return "Missing ticket ID"
        if date.fromisoformat(ticket["date"]).isoformat() != ticket["date"]:
            return "Invalid slate date"
        if ticket["category"] not in CATEGORIES:
            return "Invalid category"
        if not isinstance(ticket["book"], str) or not ticket["book"].strip():
            return "Missing sportsbook"
        if abs(_integer(ticket["odds"])) < 100:
            return "Missing or invalid American ticket price"
        lock = _utc(ticket["locked_utc"])
        legs = ticket["legs"]
        if not isinstance(legs, list) or not legs:
            return "Missing legs"
        if (len(legs) > 1) != (ticket["category"] == "Parlay"):
            return "Category and leg count disagree"
        seen = set()
        for leg in legs:
            game, player = _integer(leg["game_id"]), _integer(leg["player_id"])
            if min(game, player) <= 0:
                return "Missing game or player ID"
            if leg["market"] not in MARKETS or str(leg.get("side", "over")).lower() != "over":
                return "Unsupported market or side"
            identity = game, player, leg["market"], _line(leg["line"])
            if identity in seen:
                return "Duplicate leg"
            seen.add(identity)
            if not _utc(leg["odds_utc"]) <= lock < _utc(leg["start_utc"]):
                return "Quote must precede or equal the lock and lock must precede every game"
    except (KeyError, ValueError, TypeError, InvalidOperation, OverflowError):
        return "Invalid or missing ticket data"
    return None


def _leg(status, actual=None, reason=""):
    return dict(status=status, actual=actual, reason=reason)


def _grade_leg(ticket, leg, index):
    game, player = _integer(leg["game_id"]), _integer(leg["player_id"])
    records = index.get((ticket["date"], game, player), ())
    settled = set()
    scratch = False
    for row in records:
        try:
            status = row["Grade_Status"]
            if status not in ("FINAL", "VOID"):
                continue
            if _integer(row["Resolved_Game_ID"]) != game:
                return _leg("PENDING", reason="Unverified game")
            if _utc(row["StartTimeUTC"]) <= _utc(ticket["locked_utc"]):
                return _leg("INVALID", reason="Lock not before official start")
            if status == "VOID":
                if row.get("Void_Reason") == "Official NHL scratch":
                    if row.get("Resolved_Player_ID") != player or row.get("Scratch_Team") != leg["team"]:
                        return _leg("PENDING", reason="Scratch identity mismatch")
                    scratch = True
                settled.add(None)
                continue
            if _integer(row["Resolved_Player_ID"]) != player:
                return _leg("PENDING", reason="Unverified player")
            actual = _integer(row["Actual_" + leg["market"]])
            if actual < 0:
                raise ValueError("Invalid stat")
            settled.add(actual)
        except (KeyError, ValueError, TypeError, OverflowError):
            return _leg("PENDING", reason="Incomplete final data")
    if not settled:
        return _leg("PENDING", reason="Awaiting matching final result")
    if len(settled) > 1:
        return _leg("PENDING", reason="Conflicting final data")
    actual = settled.pop()
    if actual is None:
        return _leg("VOID", reason="Official NHL scratch" if scratch else "Explicit void")
    return _leg("WIN" if actual > _line(leg["line"]) else "LOSS", actual)


def _profit(odds):
    price = _integer(odds)
    return price / 100 if price > 0 else -100 / price


def _replay(ticket, index, conflict):
    problem = "Conflicting freezes for one ticket" if conflict else validate_ticket(ticket)
    if problem:
        return dict(ticket, status="INVALID", reason=problem, units=None, be_pct=None, leg_results=[])
    results = [_grade_leg(ticket, leg, index) for leg in ticket["legs"]]
    states = {r["status"] for r in results}
    reason = ""
    if "INVALID" in states or "PENDING" in states:
        status = "INVALID" if "INVALID" in states else "PENDING"
        reason = next(r["reason"] for r in results if r["status"] == status)
    elif states == {"VOID"}:
        status, reason = "VOID", "All legs void"
    elif "VOID" in states:
        # SGP and regular parlay void policies vary. Never invent a new price.
        status, reason = "PENDING", "Partial void requires sportsbook settlement"
    else:
        status = "LOSS" if "LOSS" in states else "WIN"
    profit = _profit(ticket["odds"])
    units = {"WIN": profit, "LOSS": -1.0, "VOID": 0.0}.get(status)
    return dict(ticket, status=status, reason=reason, units=units,
                be_pct=100 / (1 + profit), leg_results=results)


def _unique(tickets):
    by_id, conflicts = {}, set()
    for i, ticket in enumerate(tickets):
        if not isinstance(ticket, dict):
            ticket = {}
        key = (str(ticket.get("date")), str(ticket.get("id"))) if ticket.get("id") else i
        if by_id.setdefault(key, ticket) != ticket:
            conflicts.add(key)
    for key, ticket in by_id.items():
        yield ticket, key in conflicts


def grade_tickets(tickets, rows):
    """Replay frozen tickets against dict rows from tracker_DATE_GRADED.csv."""
    index = defaultdict(list)
    for row in rows:
        try:
            key = str(row["Date"]), _integer(row["Game_ID"]), _integer(row["Player_ID"])
        except (KeyError, TypeError, ValueError):
            continue
        index[key].append(row)
    return [_replay(ticket, index, conflict) for ticket, conflict in _unique(tickets)]


def summarize(graded):
    """Return per-category and overall totals. Only wins and losses risk units."""
    tickets = [dict(t, status="INVALID") if conflict else t for t, conflict in _unique(graded)]
    out = []
    for category in (*CATEGORIES, "Overall"):
        group = [t for t in tickets if category == "Overall" or t.get("category") == category]
        states = [t["status"] for t in group]
        settled = [t for t in group if t["status"] in ("WIN", "LOSS")]
        n, wins = len(settled), states.count("WIN")
        units = fsum(t["units"] for t in settled)
        out.append(dict(category=category, wins=wins, losses=n-wins, bets=n,
                        pending=states.count("PENDING"), void=states.count("VOID"),
                        invalid=states.count("INVALID"), units=units,
                        hit_pct=100*wins/n if n else None,
                        be_pct=fsum(t["be_pct"] for t in settled)/n if n else None,
                        roi_pct=100*units/n if n else None))
    return out
