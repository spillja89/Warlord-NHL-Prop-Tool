"""Compare every covered pregame over. Research only, never a ticket writer."""

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]
from ssq_grading import _utc
from ssq_rankings import MIN_RANK_GAMES, PROPS, CT, pack, unpack, breakeven, require, safe_url

WINDOWS = ("season", "L20", "L10", "prior5", "L5")
SAMPLES = dict(season=None, L20=20, L10=10, L5=5, prior5=5, prior10=10)
COLUMNS = dict(Points="points", Assists="assists", Goal="goals", SOG="shots", PPP="powerPlayPoints")
METHOD = (
    "SSQ comparison score · 30% recent and season form, 25% form relative to break-even, "
    "20% individual or on-ice production, 10% role and 15% matchup. "
    "Each appearance counts once. The latest five get 4× weight, the five before them 3×, "
    "games 11–20 get 2× and older games 1×. A 20-point gap above or below break-even "
    "maxes out the price adjustment. Goalie save percentage affects scoring props only, "
    "with half weight for projected starters and neutral treatment when unknown. "
    "Small sample marks 10–19 appearances. Season uses all games played so far. "
    "Only complete player windows are shown. Team windows are independent. "
    "The score compares plays and does not predict win probability."
)


def read(path):
    return json.loads(path.read_bytes())


def now():
    return datetime.now(timezone.utc).isoformat()


def idx(root, file, *keys):
    result = {}
    with (root / file).open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            key = tuple(r[k] for k in keys)
            require(key not in result, "Duplicate split")
            result[key] = r
    return result


def dataset(root, snapshot, run, roles):
    day = snapshot["date"]
    require(
        day == run["day"] == roles["date"]
        and run["state"] == "complete"
        and read(root / "sources.json")["cutoff_exclusive"] == day,
        "Mismatched slate dates",
    )
    times = read(root / "pp_time.json") if (root / "pp_time.json").is_file() else {}
    require(not times or times["date"] == day, "Wrong PP time date")
    return dict(
        players=read(root / "players.json"),
        roles=roles,
        games=run["games"],
        times=times.get("players", {}),
        sk=idx(root, "skater_splits.csv", "id", "window", "strength"),
        tm=idx(root, "team_splits.csv", "team", "window", "strength"),
        pp=idx(root, "official_pp.csv", "team", "window", "side"),
    )


def best_prices(snapshot, excluded):
    # Collapse a source retry, then a book, then a player/market/line.
    by_book = defaultdict(list)
    scan = _utc(snapshot["observed"])
    for x in snapshot["offers"]:
        if (x["market"], x["line"]) not in PROPS:
            continue
        try:
            stamp = _utc(x["observed"])
            require(
                0 <= (scan - stamp).total_seconds() < 540
                and safe_url(x["url"])
                and x["proof"]
                and x["book"]
                and stamp.astimezone(CT).date().isoformat() == snapshot["date"]
                and scan < _utc(x["start_utc"]),
                "Unverified quote",
            )
            breakeven(x["price"])
        except (KeyError, TypeError, ValueError, AttributeError):
            excluded["Stale or incomplete quote"] += 1
            continue
        by_book[x["game_id"], x["id"], x["market"], x["line"], x["book"]].append(x)
    prices = defaultdict(list)
    for key, offers in by_book.items():
        latest = max(_utc(x["observed"]) for x in offers)
        fresh = [x for x in offers if _utc(x["observed"]) == latest]
        if len({(x["price"], x["team"], x["name"]) for x in fresh}) > 1:
            excluded["Conflicting book quotes"] += 1
            continue
        prices[key[:-1]].append(min(fresh, key=lambda x: x["url"]))
    for group in prices.values():
        yield max(group, key=lambda x: (x["price"], _utc(x["observed"]), x["book"]))


def value(row, field):
    raw = row.get(field)
    if raw is None or raw == "":
        return None
    val = float(raw)
    require(math.isfinite(val) and val >= 0, "Invalid rate")
    return val


def display(v, kind="rate"):
    if v is None:
        return "—"
    if kind == "time":
        m, s = divmod(round(v * 60), 60)
        return f"{m}:{s:02d}"
    if kind == "pct":
        return f"{v:.1f}%"
    return f"{v:.3f}" if kind == "xg" else f"{v:.2f}"


def tables(d, p, day):
    team, opp, pid = p["team"], p["opponent"], str(p["id"])
    # Keep the shared table layout for archived reports. Only skater windows
    # depend on this player's appearances, including after a trade or injury.
    available = set(WINDOWS)
    if len(p["games"]) < 20:
        available.remove("L20")

    def get(table, code, mode, w):
        if table == "sk" and w not in available:
            return {}
        row = d[table].get((code, w, mode), {})
        if row:
            if (
                row["last"] >= day
                or (SAMPLES[w] and int(row["gp"]) != SAMPLES[w])
                or (
                    table == "sk"
                    and (
                        row["last"] != p["form"][w]["last"]
                        or row["first"] != p["form"][w]["first"]
                        or int(row["gp"]) != p["form"][w]["gp"]
                        or row["team"] != team
                    )
                )
            ):
                return {}
        return row

    info = {}

    def add(target, label, key, table, abbr, mode, metric, style="rate"):
        items = [value(get(table, abbr, mode, w), metric) for w in WINDOWS]
        info[key] = dict(zip(WINDOWS, items))
        target.append([label] + [display(v, style) for v in items])

    pl, mt = [], []
    for label, key, strength, metric, style in (
        ("Ice time / game", "toi", "all", "min_per_game", "time"),
        ("Shots / game", "shots", "all", "SOG_pg", "rate"),
        ("Attempts / game", "attempts", "all", "attempts_pg", "rate"),
        ("Individual xG / game", "ixg", "all", "ixG_pg", "xg"),
        ("Primary assists / game", "a1", "all", "primary_pg", "rate"),
        ("5v5 time / game", "evtime", "5on5", "min_per_game", "time"),
        ("5v5 shots / game", "evshots", "5on5", "SOG_pg", "rate"),
        ("5v5 on-ice xGF / game", "ev", "5on5", "onIce_xGF_pg", "xg"),
        ("5v4 time / game", "pptime", "5on4", "min_per_game", "time"),
        ("5v4 on-ice xGF / game", "ppx", "5on4", "onIce_xGF_pg", "xg"),
        ("5v4 individual xG / game", "ppix", "5on4", "ixG_pg", "xg"),
    ):
        add(pl, label, key, "sk", pid, strength, metric, style)
    official = d.get("times", {}).get(pid, {})
    if official:
        pl.insert(
            8,
            ["PP time / game (all strengths)"]
            + [display(official[w] / 60, "time") if w in available and official.get(w) is not None else "—"
               for w in WINDOWS],
        )
    for label, fn in (
        ("PP goals + assists", lambda f: f"{f['ppg']} + {f['ppp_points']-f['ppg']}"),
        ("Player PPP / team PP goals", lambda f: f"{f['ppp_points']}/{f['team_ppg']}"),
        ("PP goal involvement", lambda f: display(f.get("ppp_involvement_pct"), "pct")),
    ):
        cells = []
        for w in WINDOWS:
            if w not in available:
                cells.append("—")
                continue
            start = 5 if w == "prior5" else 0
            sample = p["games"][start:][: SAMPLES[w]]
            form = dict(
                p["form"][w],
                ppg=sum(g["powerPlayGoals"] for g in sample),
                ppp_points=sum(g["powerPlayPoints"] for g in sample),
            )
            cells.append(fn(form) if label == "PP goals + assists" or form.get("team_ppg") else "—")
        pl.append([label, *cells])
    for label, key, t, mode, metric in (
        ("5v5 xGF", "for", team, "5on5", "xGF60"),
        ("5v5 xGA", "against", opp, "5on5", "xGA60"),
        ("5v5 shots for", "sf", team, "5on5", "SF60"),
        ("5v5 shots allowed", "sa", opp, "5on5", "SA60"),
        ("PP xGF", "ppfor", team, "5on4", "xGF60"),
        ("PK xGA", "pkagainst", opp, "4on5", "xGA60"),
        ("PP goals", "ppgf", team, "5on4", "GF60"),
        ("PK goals allowed", "pkga", opp, "4on5", "GA60"),
    ):
        add(mt, f"{t} {label} / 60", key, "tm", t, mode, metric)
    for code, side, tag in ((team, "PP", "own"), (opp, "PK", "opp")):
        add(mt, f"{code} {side} %", tag + "pct", "pp", code, side, "pct", "pct")
        add(mt, f"{code} {side} chances / game", tag + "opp", "pp", code, side, "opps_pg")
        goals = "PPG scored" if side == "PP" else "PPG allowed"
        for label, metric, den in (
            (goals + " / chances", "goals", "opps"),
            ("Games with 1+ " + goals, "games_1plus", "gp"),
            ("Games with 2+ " + goals, "games_2plus", "gp"),
        ):
            cells = [get("pp", code, side, w) for w in WINDOWS]
            mt.append([f"{code} {label}", *[f"{r[metric]}/{r[den]}" if r else "—" for r in cells]])
    return pl, mt, info


def scale(x, low, high):
    """Comparison only. Clamp extreme observations to avoid one-game spikes."""
    return max(0.0, min(1.0, (x - low) / (high - low)))


def rank_case(offer, p, role, goalie, info, forms, day):
    m, line = offer["market"], offer["line"]
    be = breakeven(offer["price"])
    # Disjoint observations: most recent five, previous five, prior ten, older games.
    games = p["games"]
    outcomes = [g[COLUMNS[m]] > line for g in games]
    weights = [2 if i < 5 else 1.5 if i < 10 else 1 if i < 20 else 0.5 for i in range(len(games))]
    form = sum(w * h for w, h in zip(weights, outcomes)) / sum(weights)
    price = scale(form - be / 100, -0.20, 0.20)

    def rate(k):
        vals = info[k]
        require(vals["L10"] is not None, "Missing L10 " + k)
        return 0.65 * vals["L10"] + 0.35 * (vals["season"] if vals["season"] is not None else vals["L10"])

    def scaled(k, lo, hi):
        return scale(rate(k), lo, hi)

    role_code = role.get("unit")
    pp_role = {"PP1": 1, "PP2": 0.55}.get(role_code, 0)
    ev_role = {"L1": 1, "L2": 0.8, "L3": 0.4, "L4": 0.15, "D1": 1, "D2": 0.7, "D3": 0.35}.get(
        role.get("line"), 0.4
    )
    pp_time = scaled("pptime", 0, 4)
    if m == "PPP":
        opportunity = 0.55 * pp_role + 0.45 * pp_time
        production = 0.8 * scaled("ppx", 0, 0.65) + 0.2 * scale(
            sum(g["powerPlayPoints"] for g in games[:10]), 0, 8
        )
    else:
        opportunity = 0.4 * ev_role + 0.4 * scaled("toi", 10, 23) + 0.2 * pp_role
        if m == "Goal":
            production = 0.75 * scaled("ixg", 0, 0.52) + 0.25 * scaled("shots", 0.5, 4)
        elif m == "SOG":
            production = 0.6 * scaled("shots", 0.5, 4) + 0.4 * scaled("attempts", 1, 8)
        elif m == "Assists":
            production = (
                0.45 * scaled("a1", 0, 0.60) + 0.35 * scaled("ev", 0.2, 1.1) + 0.20 * scaled("ppx", 0, 0.65)
            )
        else:
            production = (
                0.3 * scaled("ixg", 0, 0.52)
                + 0.3 * scaled("a1", 0, 0.60)
                + 0.25 * scaled("ev", 0.2, 1.1)
                + 0.15 * scaled("ppx", 0, 0.65)
            )
    opp = p["opponent"]
    ev = (scaled("for", 1.6, 3.5) + scaled("against", 1.6, 3.5)) / 2
    power = (
        scaled("ppfor", 4, 13)
        + scaled("pkagainst", 4, 13)
        + scaled("ownpct", 8, 35)
        + 1
        - scaled("opppct", 55, 93)
        + scaled("ownopp", 1.5, 4.5)
        + scaled("oppopp", 1.5, 4.5)
    ) / 6
    sv = goalie.get("sv")
    confirmed = goalie.get("status") == "Confirmed"
    goalie_score = 0.5
    if sv is not None and goalie.get("name") and 0.5 <= sv <= 1:
        goalie_score = 0.5 + (0.5 - scale(sv, 0.86, 0.93)) * (1 if confirmed else 0.5)
    if m == "SOG":
        matchup = (scaled("sf", 20, 35) + scaled("sa", 20, 35)) / 2
    else:
        pp_share = 1 if m == "PPP" else min(0.45, rate("pptime") / 9)
        matchup = 0.80 * ((1 - pp_share) * ev + pp_share * power) + 0.20 * goalie_score
    score = round(30 * form + 25 * price + 20 * production + 10 * opportunity + 15 * matchup, 2)

    def v(k, w="L10", kind="rate"):
        return display(info[k][w], kind)

    if m == "PPP":
        form10 = p["form"]["L10"]
        share = (
            f" He was involved in {form10['ppp_points']} of {form10['team_ppg']} team PP goals in those appearances."
            if form10.get("team_ppg")
            else ""
        )
        why = (
            f"{v('pptime',kind='time')} per game at 5v4 over ten games. On-ice xGF/game went from "
            f"{v('ppx','prior5','xg')} in the prior five to {v('ppx','L5','xg')} in the last five.{share} "
            f"{p['team']} generated {v('ppfor')} xGF/60 against a {opp} kill allowing {v('pkagainst')} xGA/60 "
            f"and killing {v('opppct',kind='pct')} over ten games."
        )
        risk = f"{opp} faced {v('oppopp')} shorthanded chances per game over ten. " + (
            "The player is outside the projected first unit."
            if role_code != "PP1"
            else "A first-unit goal can still go through other skaters."
        )
    elif m == "SOG":
        why = (
            f"{v('shots')} shots from {v('attempts')} attempts per game over ten. "
            f"{p['team']} averaged {v('sf')} shots/60 at 5v5 and {opp} allowed {v('sa')}."
        )
        risk = f"Five-game shot volume moved from {v('shots','prior5')} to {v('shots','L5')} per game. Blocks and misses do not count."
    else:
        key = {"Goal": "ixg", "Points": "ev", "Assists": "a1"}[m]
        metric = {"Goal": "individual xG", "Points": "5v5 on-ice xGF", "Assists": "primary assists"}[m]
        why = (
            f"{v(key)} {metric} per game and {v('pptime',kind='time')} of 5v4 time over ten. "
            f"At 5v5, {p['team']} generated {v('for')} xGF/60 and {opp} allowed {v('against')} xGA/60. "
            f"On the power play, {p['team']} generated {v('ppfor')} xGF/60 against a kill allowing {v('pkagainst')}."
        )
        risk = (
            f"Five-game {metric} per game moved from {v(key,'prior5')} to {v(key,'L5')}. "
            + {
                "Goal": "Shot quality can fluctuate even with stable minutes.",
                "Assists": "The pass still needs a teammate to finish.",
                "Points": (
                    "One scoring play cannot cover two points."
                    if line > 1
                    else "On-ice chances can bypass this player."
                ),
            }[m]
        )
    if not confirmed and m != "SOG":
        risk += " The opposing starter is unconfirmed."
    if len(games) < 20:
        why += (f" Small sample. He cleared this line in {forms[-1][1]} games this season "
                f"({forms[-1][2]}) versus {be:.1f}% break-even.")
    else:
        why += f" The last 20 hit rate was {forms[2][2]} versus {be:.1f}% break-even."
    parts = [
        round(w * v, 2)
        for w, v in zip((30, 25, 20, 10, 15), (form, price, production, opportunity, matchup))
    ]
    return score, why, risk, parts


def make_row(x, data, day, tables_cache):
    pid = str(x["id"])
    p = data["players"].get(pid)
    require(
        p and all(p[k] == x[k] for k in ("id", "name", "team", "game", "game_id", "start_utc")),
        "No matching NHL log",
    )
    games = p["games"]
    require(len(games) >= MIN_RANK_GAMES, f"Fewer than {MIN_RANK_GAMES} appearances")
    dates = [g["gameDate"] for g in games]
    require(
        dates == sorted(set(dates), reverse=True) and dates[0] < day
        and len({g["gameId"] for g in games}) == len(games),
        "Incomplete or future log",
    )
    roles = data["roles"]
    role = roles["players"].get(pid) or {}
    require(
        role.get("status") not in ("Scratch", "Injured", "Questionable"), "Unavailable or uncertain player"
    )
    require(
        role.get("team") == x["team"]
        and role.get("name") == x["name"]
        and role.get("status") in ("Projected", "Confirmed")
        and (role.get("line") or role.get("unit"))
        and role.get("url"),
        "Unverified lineup",
    )
    require(x["market"] != "PPP" or role.get("unit") in ("PP1", "PP2"), "No verified power-play unit")
    goalie = roles["goalies"].get(p["opponent"]) or {}
    if pid not in tables_cache:
        tables_cache[pid] = tables(data, p, day)
    pl, mt, info = tables_cache[pid]
    forms = []
    for label, n in (("L5", 5), ("L10", 10), ("L20", 20), ("Season", None)):
        if n and n > len(games):
            continue
        raw = [g[COLUMNS[x["market"]]] for g in games[:n]]
        hits = sum(s > x["line"] for s in raw)
        forms.append([label, f"{hits}/{len(raw)}", f"{100*hits/len(raw):.1f}%", f"{sum(raw)/len(raw):.2f}"])
    score, why, risk, parts = rank_case(x, p, role, goalie, info, forms, day)
    sources = [
        ["NHL game log", p["source"]],
        ["MoneyPuck", "https://moneypuck.com/data.htm"],
        ["Lineup", role["url"]],
        ["Odds", x["url"]],
        ["NHL schedule", "https://api-web.nhle.com/v1/schedule/" + day],
    ]
    for k, label in (("line_url", "Lines"), ("unit_url", "PP units")):
        if role.get(k) and role[k] != role["url"]:
            sources.append([label, role[k]])
    times = data.get("times", {}).get(pid, {})
    if times.get("url"):
        sources.append(["NHL PP time", times["url"]])
    goalie_line = [
        p["opponent"],
        goalie.get("name") or "Starter unknown",
        goalie.get("status") or "Unknown",
    ]
    for k, title, digits in (("sv", "SV%", 3), ("gaa", "GAA", 2), ("gsax", "GSAx", 1)):
        if goalie.get(k) is not None:
            goalie_line.append(f"{title} {goalie[k]:.{digits}f}")
    for k, title in (("url", "Starter"), ("stats_url", "Goalie stats"), ("gsax_url", "GSAx")):
        if goalie.get(k):
            sources.append([title, goalie[k]])
    identity = {
        k: x[k] for k in ("id", "team", "game", "game_id", "start_utc", "price", "book", "observed", "url")
    }
    if len(games) < 20:
        identity["sample_games"] = len(games)
    return dict(
        **identity,
        prop=PROPS[x["market"], x["line"]],
        player=x["name"],
        be=breakeven(x["price"]),
        role=" · ".join(
            filter(None, [role["status"], role.get("line"), role.get("unit") or "PP unit unverified"])
        ),
        goalie=" · ".join(goalie_line),
        why=why,
        risk=risk,
        score=score,
        forms=forms,
        player_rows=pl,
        matchup=mt,
        sources=sources,
        locked=False,
        parts=parts,
    )


def build(snapshot, data, created):
    day = snapshot["date"]
    require(
        _utc(snapshot["observed"]) <= _utc(data["roles"]["observed"]) <= _utc(created)
        and _utc(data["roles"]["observed"]).astimezone(CT).date().isoformat() == day,
        "Wrong lineup observation time",
    )
    games = {
        int(gid): dict(
            game=g["game"],
            game_id=int(gid),
            start_utc=g["start_utc"],
            state="closed" if _utc(g["start_utc"]) <= _utc(created) else g["state"],
            ranked=0,
            counts=dict.fromkeys(PROPS.values(), 0),
            note="",
        )
        for gid, g in data["games"].items()
    }
    excluded, rows, seen, cache = Counter(), [], Counter(), {}
    for x in best_prices(snapshot, excluded):
        g = games.get(x["game_id"])
        if (
            not g
            or g["state"] != "priced"
            or x["game"] != g["game"]
            or x["start_utc"] != g["start_utc"]
            or x["team"] not in g["game"].split("@")
        ):
            excluded["Closed or unverified matchup"] += 1
            continue
        seen[x["game_id"]] += 1
        try:
            row = make_row(x, data, day, cache)
        except ValueError as ex:
            excluded[str(ex)] += 1
            continue
        except (KeyError, TypeError, IndexError):
            excluded["Incomplete source data"] += 1
            continue
        g["ranked"] += 1
        g["counts"][row["prop"]] += 1
        rows.append(row)
    counts = Counter()
    rows.sort(key=lambda r: (-r["score"], r["player"], r["prop"], r["id"]))
    for rank, row in enumerate(rows, 1):
        counts[row["prop"]] += 1
        row.update(rank=rank, prop_rank=counts[row["prop"]])
    for gid, g in games.items():
        if g["state"] == "closed":
            g["note"] = "Outside the pregame window."
        elif g["state"] != "priced":
            g["note"] = "No verified price coverage."
        else:
            n = seen[gid]
            note = f"{n} distinct priced props reviewed. {n-g['ranked']} lacked verified research or availability."
            if n < 12:
                note += " Limited price coverage."
            missing = [p for p, c in g["counts"].items() if not c]
            if missing:
                note += " No qualifying rows for " + ", ".join(missing) + "."
            g["note"] = note
    slate = dict(
        schema=1,
        date=day,
        observed=snapshot["observed"],
        created=created,
        roles_observed=data["roles"]["observed"],
        games=list(games.values()),
        props=list(PROPS.values()),
        method=METHOD,
        rows=rows,
        excluded=dict(excluded),
    )
    doc = pack(slate)
    require(unpack(doc, day) == slate, "SSQ ranking round-trip failed")
    return doc


def write_new(path, doc):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(doc, f, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")


def pp_subjects(players, roles):
    return {
        pid: p for pid, p in players.items()
        if len(p["games"]) >= MIN_RANK_GAMES and roles["players"].get(pid, {}).get("unit")
    }


def research(day, coverage, root):
    import slate_inputs, slate_roles, slate_pp_time

    require(day == datetime.now(CT).date().isoformat(), "Use today's Central date")
    folder = root / day
    path = folder / "rankings.json"
    if path.exists():
        print("Already ranked. No second run.")
        return
    raw = coverage.read_bytes()
    snapshot = json.loads(raw)
    require(day == snapshot["date"], "Wrong odds date")
    if not snapshot["games"]:
        print("Off day. No card.")
        return
    run = slate_inputs.collect(day, coverage, root=root)
    require(run["coverage_sha256"] == hashlib.sha256(raw).hexdigest(), "Changed coverage")
    role_path = folder / "roles.json"
    if not role_path.exists():
        write_new(role_path, slate_roles.collect(day, snapshot))
    roles = read(role_path)
    if not (folder / "pp_time.json").exists():
        subjects = pp_subjects(read(folder / "players.json"), roles)
        write_new(folder / "pp_time.json", slate_pp_time.collect(day, subjects, cache=root / "pp_reports"))
    data = dataset(folder, snapshot, run, roles)
    doc = build(snapshot, data, now())
    write_new(path, doc)
    print(day, len(doc["rows"]), "ranked", doc["excluded"])
    for g in doc["games"]:
        print(g["game"], g["ranked"], g["note"])
    for row in doc["rows"]:
        if row["rank"] <= 10 or row["prop_rank"] == 1:
            badge = f" · Small sample · {row['sample_games']} games" if "sample_games" in row else ""
            print(row["rank"], row["player"], row["prop"], row["price"], row["book"], f"{row['score']}{badge}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True)
    parser.add_argument("--coverage", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=HERE / "research")
    args = parser.parse_args()
    research(args.date, args.coverage, args.root)
