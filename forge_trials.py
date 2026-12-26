"""Independent forward observations. No historical replay or legacy ranking input."""
from collections import defaultdict
from datetime import date
import json
import logging
import math

import pandas as pd

from hot_players import number, player_id, quotes, text

VERSION = "forge-trials-20261226-1"
START = "2026-12-26"
RULES = [
    ["Ember Link", "Assists", 0.5, 88, "PPxGF60_0>=9 & SOG_delta5>=-1.1",
     "Season PP on-ice xGF/60 ≥9.0 · L5 shots/game change ≥−1.1"],
    ["Molten Thread", "Points", 0.5, 77, "PPG60_0<=0.25 & PPxGF60_5>=9.1",
     "Season PP goals per 60 total minutes ≤0.25 · L5 PP on-ice xGF/60 ≥9.1"],
    ["Twin Temper", "Points", 1.5, 80, "PPxGF_5>=0.42 & KxGA_10>=7.81",
     "L5 PP on-ice xGF/game ≥0.42 · opponent L10 4v5 xGA/60 ≥7.81"],
    ["Crucible", "Goal", 0.5, 0, "HD_delta5>=0.3 & DGA_10<=2.65",
     "L5 high-danger attempts/game change ≥+0.30 · opponent L10 5v5 GA/60 ≤2.65"],
    ["Hammerfall", "SOG", 2.5, 0, "SV_5<=0.889 & EVmin_5>=14.9",
     "Goalie L5 save rate ≤.889 · L5 5v5 minutes/game ≥14.9"],
    ["Flashpoint", "PPP", 0.5, 0, "PPonAttempts_10>=6.1 & Attempts60_0>=16.1",
     "L10 PP on-ice attempts/game ≥6.1 · season individual attempts/60 ≥16.1"],
]
STATUS = {r[0]: status for r, status in zip(RULES, (
    "Forward test", "Forward test", "Forward test", "Watch", "Watch", "Parked"))}
_KNOWN = {r[0]: r[1:3] for r in RULES}
_log = logging.getLogger(__name__)


def _sum(rows, key):
    values = [number(getattr(row, key, None)) for row in rows]
    if not values or any(v is None or v < 0 for v in values):
        return math.nan
    return math.fsum(values)


def _per60(count, seconds):
    return count * 3600 / seconds if seconds > 0 else math.nan


def _index(rows):
    return [(r.gameId, str(r.gameDate)[:10].replace("-", "")) for r in rows]


def _groups(frame, field, day):
    """One date per appearance. Preserve zero-minute special-team situations."""
    groups = defaultdict(list)
    if (not isinstance(frame, pd.DataFrame) or frame.empty
            or not {field, "gameDate", "gameId"}.issubset(frame)):
        return groups
    for row in frame.itertuples(index=False):
        d = str(row.gameDate)[:10].replace("-", "")
        gid = number(row.gameId)
        if (gid is not None and 2026020001 <= gid <= 2026029999
                and len(d) == 8 and d.isdigit() and "20260929" <= d < day.replace("-", "")):
            groups[getattr(row, field), getattr(row, "situation", "all")].append(row)
    result = {}
    for key, rows in groups.items():
        rows.sort(key=lambda r: str(r.gameDate)[:10].replace("-", ""))
        if len({r.gameId for r in rows}) == len({r.gameDate for r in rows}) == len(rows):
            result[key] = rows
    return result


def features(src, day, skater_report=None):
    """Consume the already-fetched MoneyPuck and official prior game inputs."""
    out = {}
    skaters = _groups(src.get("skaters"), "playerId", day)
    report = _groups(skater_report, "playerId", day)
    for (pid, sit), rows in skaters.items():
        if sit != "all":
            continue
        idx = _index(rows)
        p = {"dates": [d for _, d in idx], "attempts": _sum(rows, "I_F_shotAttempts")}
        goals = report.get((pid, "all"), [])
        if _index(goals) == idx:
            p["ppg"] = _sum(goals, "ppGoals")
        if len(rows) >= 10:
            p["HD_delta5"] = (_sum(rows[-5:], "I_F_highDangerShots")
                              - _sum(rows[-10:-5], "I_F_highDangerShots")) / 5
        pp = skaters.get((pid, "5on4"), [])
        if _index(pp) == idx:
            p["PPxGF60_0"] = _per60(_sum(pp, "OnIce_F_xGoals"), _sum(pp, "icetime"))
            if len(pp) >= 5:
                five = pp[-5:]
                xg = _sum(five, "OnIce_F_xGoals")
                p["PPxGF_5"] = xg / 5
                p["PPxGF60_5"] = _per60(xg, _sum(five, "icetime"))
            if len(pp) >= 10:
                p["PPonAttempts_10"] = _sum(pp[-10:], "OnIce_F_shotAttempts") / 10
        ev = skaters.get((pid, "5on5"), [])
        if len(ev) >= 5 and _index(ev) == idx:
            p["EVmin_5"] = _sum(ev[-5:], "icetime") / 300
        out["p", pid] = p

    official = defaultdict(list)
    for gid, d, away, home, *_ in src.get("official", []):
        if d < day:
            for team in (away, home):
                official[team].append((gid, d.replace("-", "")))
    teams = _groups(src.get("teams"), "team", day)
    for (team, sit), rows in teams.items():
        if len(rows) < 10 or sit not in ("4on5", "5on5"):
            continue
        if team in official and _index(rows) != sorted(official[team], key=lambda x: x[1]):
            continue
        metric, column = (("KxGA_10", "xGoalsAgainst") if sit == "4on5"
                          else ("DGA_10", "goalsAgainst"))
        t = out.setdefault(("t", team), {"official": team in official})
        t[metric] = (_per60(_sum(rows[-10:], column), _sum(rows[-10:], "iceTime")), len(rows))

    for (gid, sit), rows in _groups(src.get("goalies"), "playerId", day).items():
        if sit != "all" or not math.isfinite(_sum(rows, "icetime")):
            continue
        played = [r for r in rows if r.icetime > 0]
        if len(played) < 5:
            continue
        shots, ga = _sum(played[-5:], "ongoal"), _sum(played[-5:], "goals")
        if shots > 0 and ga <= shots:
            out["g", gid] = {"SV_5": 1 - ga / shots, "gp": len(played)}
    return out


def _seconds(value):
    try:
        m, s = map(int, value.split(":"))
        if m >= 0 and 0 <= s < 60 and m + s > 0:
            return 60*m + s
    except (AttributeError, ValueError):
        pass
    return math.nan


def inputs(r, feat, day):
    """A missing input removes only rules that depend on it."""
    values = {}
    pid = number(r.get("Player_ID"))
    p = feat.get(("p", pid))
    if p:
        try:
            history = json.loads(r["Form_Log"])
            rows = sorted(history["games"], key=lambda g: g["d"])
            if (history["season"] != "2026-27" or
                    ("player_id" in history and number(history["player_id"]) != pid) or
                    [g["d"].replace("-", "") for g in rows] != p["dates"] or
                    any(date.fromisoformat(g["d"]).isoformat() >= day for g in rows)):
                rows = []
        except (KeyError, TypeError, ValueError, AttributeError):
            rows = []
        if rows:
            values.update({k: v for k, v in p.items() if k not in ("dates", "attempts", "ppg")})
            seconds = math.fsum(_seconds(g.get("toi")) for g in rows)
            values["PPG60_0"] = _per60(p.get("ppg", math.nan), seconds)
            values["Attempts60_0"] = _per60(p["attempts"], seconds)
            if len(rows) >= 10:
                shots = [number(g.get("s")) for g in rows[-10:]]
                if all(x is not None and x >= 0 and x.is_integer() for x in shots):
                    values["SOG_delta5"] = (sum(shots[5:]) - sum(shots[:5])) / 5
    t = feat.get(("t", r.get("Opp")), {})
    for key in ("KxGA_10", "DGA_10"):
        if key in t:
            v, gp = t[key]
            check = number(r.get("Opp_Team_GP"))
            if check == gp or (check is None and t["official"]):
                values[key] = v
    g = feat.get(("g", number(r.get("Opp_Goalie_ID"))))
    if g and number(r.get("Opp_GP")) == g["gp"]:
        values["SV_5"] = g["SV_5"]
    return {k: round(v, 7) for k, v in values.items() if math.isfinite(v)}


def _passes(condition, values):
    op = ">=" if ">=" in condition else "<="
    field, threshold = condition.split(op)
    if field not in values:
        return False
    return values[field] >= float(threshold) if op == ">=" else values[field] <= float(threshold)


def _matches(r, values):
    if text(r.get("Odds_Name_Ambiguous")).lower() in {"true", "1", "1.0", "yes"}:
        return []
    available = {(q["market"], q["line"]): q for q in quotes([r])}
    matches = []
    for name, market, line, floor, expr, _ in RULES:
        q = available.get((market, line))
        if not q:
            continue
        if market != "PPP" and text(r.get("Matrix_" + market)) != "Green":
            continue
        if floor and (number(r.get("Conf_" + market)) or 0) < floor:
            continue
        if all(_passes(c, values) for c in expr.split(" & ")):
            matches.append([name, market, line, q["odds"], q["book"]])
    return matches


def matches(r, feat, day):
    return _matches(r, inputs(r, feat, day))


def _valid(r, day, stamp):
    start = pd.to_datetime(r.get("StartTimeUTC"), utc=True, errors="coerce")
    checked = pd.to_datetime(r.get("Odds_Checked_UTC"), utc=True, errors="coerce")
    return (START <= day < "2027-05-01" and str(r.get("Date"))[:10] == day
            and bool(player_id(r.get("Game_ID")) and player_id(r.get("Player_ID")))
            and pd.notna(start) and pd.notna(checked) and pd.notna(stamp)
            and checked <= stamp < start
            and stamp.tz_convert("America/Chicago").date().isoformat() == day)


def capture(frame, day, src, skater_report=None):
    if frame.empty or not START <= day < "2027-05-01":
        return frame
    feat = features(src, day, skater_report)
    stamp = pd.Timestamp.now(tz="UTC")
    data, tags = [], []
    for row in frame.to_dict("records"):
        raw_values, raw_matches = "", ""
        try:
            if _valid(row, day, stamp):
                values = inputs(row, feat, day)
                raw_matches = json.dumps(_matches(row, values), separators=(",", ":"))
                raw_values = json.dumps(values, separators=(",", ":"), allow_nan=False)
        except (KeyError, ValueError, TypeError, OverflowError):
            _log.warning("Unusable Forge trial inputs for player %s", row.get("Player_ID"))
        data.append(raw_values)
        tags.append(raw_matches)
    return frame.assign(Forge_Trial_Version=VERSION, Forge_Trial_UTC=stamp.isoformat(),
                        Forge_Trial_Inputs=data, Forge_Trial_Matches=tags)


def saved(r):
    """Read frozen matches only, with no source lookup and no re-evaluation."""
    if text(r.get("Forge_Trial_Version")) != VERSION:
        return []
    try:
        stamp = pd.to_datetime(r["Forge_Trial_UTC"], utc=True, errors="coerce")
        if not _valid(r, str(r["Date"])[:10], stamp):
            return []
        if "Frozen_At_UTC" in r:
            frozen = pd.to_datetime(r["Frozen_At_UTC"], utc=True, errors="coerce")
            start = pd.to_datetime(r["StartTimeUTC"], utc=True, errors="coerce")
            if not stamp <= frozen < start:
                return []
        payload = json.loads(r["Forge_Trial_Matches"])
        if not isinstance(payload, list):
            return []
        return [v for v in payload if isinstance(v, list) and len(v) == 5
                and isinstance(v[0], str) and _KNOWN.get(v[0]) == v[1:3]
                and type(v[3]) in (float, int) and math.isfinite(v[3]) and abs(v[3]) >= 100
                and isinstance(v[4], str) and text(v[4])]
    except (KeyError, TypeError, ValueError, OverflowError):
        return []


def returns(frame):
    """Grade each frozen trial independently, one unit per player, game and rule."""
    if "Forge_Trial_Version" not in frame:
        return []
    plays = {}
    for r in frame.loc[frame.Forge_Trial_Version.eq(VERSION)].to_dict("records"):
        if text(r.get("Grade_Status")) != "FINAL":
            continue
        pid = player_id(r.get("Resolved_Player_ID"))
        game = player_id(r.get("Game_ID"))
        if not pid or pid != player_id(r.get("Player_ID")):
            continue
        if text(r.get("Resolved_Game_ID")) and player_id(r["Resolved_Game_ID"]) != game:
            continue
        for name, market, line, price, _ in saved(r):
            actual = number(r.get("Actual_" + market))
            if actual is None or actual < 0 or not actual.is_integer():
                continue
            won = actual > line
            pay = price / 100 if price > 0 else -100 / price
            plays[name, game, pid] = won, pay if won else -1, 100 / (1+pay)
    results = []
    for name, status in STATUS.items():
        keys = [k for k in plays if k[0] == name]
        if not keys:
            continue
        hits, units, be = map(sum, zip(*(plays[k] for k in keys)))
        n = len(keys)
        results.append({"Move": name, "Status": status, "Record": f"{hits}/{n}",
                        "Hit": f"{hits/n:.1%}", "BE": f"{be/n:.1f}%",
                        "Players": len({k[2] for k in keys}), "Games": len({k[1] for k in keys}),
                        "Units": round(units, 2), "ROI": f"{units/n:+.1%}"})
    return results
