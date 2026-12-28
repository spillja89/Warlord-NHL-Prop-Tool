"""Stage a researched Warlord NHL SSQ card locally. No remote writes or bets."""
import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path[:0] = [str(BASE), str(BASE.parent), str(HERE)]
from ssq_store import CT, check_lock, check_starts, dump, freeze, replay, empty_results
from ssq_reports import check_report, freeze_report, evaluate
from ssq_grading import _utc
from ssq_rankings import PROPS, mark_tickets, unpack

FIELDS = {
    ("Goal", .5): ("G", "goals"), ("Assists", .5): ("A", "assists"),
    ("Assists", 1.5): ("A2", "assists"), ("Points", .5): ("P", "points"),
    ("Points", 1.5): ("P2", "points"), ("PPP", .5): ("PPP", "powerPlayPoints"),
    **{("SOG", i - .5): ("SOG" + str(i), "shots") for i in range(2, 6)}
}
PERIODS = ("season", "L20", "prior10", "L10", "L5")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def require(test, reason):
    if not test:
        raise ValueError(reason)


def utcnow():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def index(root, file, *keys):
    with (root / file).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    result = {tuple(r[k] for k in keys): r for r in rows}
    require(len(result) == len(rows), "Duplicate research row")
    return result


def prepare(plan, day):
    require(plan["date"] == day, "Use the current Central date")
    root = HERE / "research" / day
    slate = unpack(read(root / "rankings.json"), day, utcnow())
    eligible = {(r["game"],r["id"],r["prop"]): r for r in slate["rows"]}
    sources = read(root / "sources.json")
    require(sources["cutoff_exclusive"] == day, "Wrong research date")
    players = read(root / "players.json")
    props, active = {}, []
    for row in plan["props"]:
        key, pid = row["key"], row["id"]
        p = players[str(pid)]
        require(key not in props and p["id"] == pid, "Duplicate key or wrong player")
        require(p["name"] == row["name"] and p["game"] == row["game"], "Player or game changed")
        stat, col = FIELDS[row["market"], row["line"]]
        label = PROPS.get((row["market"], row["line"]))
        ranked = eligible.get((row["game"],pid,label))
        if label:
            require(ranked is not None, "Not eligible for this morning's slate")
            if row.get("category") or key in plan["top"]:
                require(row["price"] == ranked["price"] and row["book"] == ranked["book"] and
                        row["url"] == ranked["url"] and _utc(row["observed"]) == _utc(ranked["observed"]),
                        "Use the verified best quote for a main or top pick")
        games = p["games"]
        dates = [g["gameDate"] for g in games]
        require(len(dates) >= 20 and dates == sorted(set(dates), reverse=True) and
                dates[0] < day, "Need 20 or more distinct prior games in order")
        for w, sample in (("L5", games[:5]), ("L10", games[:10]), ("L20", games[:20]),
                          ("prior10", games[10:20]), ("season", games)):
            hits = sum(g[col] > row["line"] for g in sample)
            require(p["form"][w][stat] == f"{hits}/{len(sample)}", "Form mismatch")
        leg = {k: p[k] for k in ("team", "game", "game_id", "start_utc")}
        leg.update(player_id=pid, player=p["name"], market=row["market"],
                   line=row["line"], odds_utc=row["observed"])
        require(_utc(utcnow()) < _utc(leg["start_utc"]), "This game has started")
        t = dict(id=key, legs=[leg], book=row["book"], odds=row["price"], source=row["url"],
                 rationale=row["why"], hits=[int(p["form"][w][stat].split("/")[0])
                                            for w in ("L5", "L10", "L20")])
        props[key] = t
        if row.get("category"):
            require(row["category"] in {"Single", "Longshot"}, "Use a separately quoted ticket for priced parlays")
            require(len(row["sections"]) >= 2, "Missing matchup detail")
            active.append((dict(t, category=row["category"]), row))
    top, combos = plan["top"], plan["combos"]
    require(len({s["kind"] for s in combos}) == len(combos), "One option per combo type")
    report = dict(tickets=list(props.values()), top=top,
                  extra=[k for k in props if k not in top], combos=combos)
    lock = dict(tickets=[pair[0] for pair in active])
    stamp = utcnow()
    check_report(dict(report, schema=1, date=day, locked_utc=stamp,
                      tickets=[dict(t, date=day, locked_utc=stamp, category="Single")
                               for t in props.values()]), day)
    check_lock(dict(schema=1, date=day, locked_utc=stamp,
                    tickets=[dict(t, date=day, locked_utc=stamp) for t in lock["tickets"]]), day)
    return root, players, lock, report, [pair[1] for pair in active]


def analysis_for(root, players, lock, rows):
    skaters = index(root, "skater_splits.csv", "id", "window", "strength")
    teams = index(root, "team_splits.csv", "team", "window", "strength")
    special = index(root, "official_pp.csv", "team", "window", "side")
    day = lock["date"]
    stories = []
    for t, r in zip(lock["tickets"], rows, strict=True):
        leg, = t["legs"]
        pid = str(leg["player_id"])
        player = players[pid]
        team, opp = player["team"], player["opponent"]
        stat, col = FIELDS[leg["market"], leg["line"]]
        f = player["form"]
        forms = []
        for win in ("L5", "L10", "L20", "season"):
            hit = f[win][stat]
            n, d = map(int, hit.split("/"))
            forms.append([win.capitalize(), hit, f"{100*n/d:.1f}%", f"{f[win][col + '_per_game']:.2f}"])
        trend = [["Hits", f["prior10"][stat], f["L10"][stat]]]
        for title, strength, field in (
            ("5v5 minutes/game", "5on5", "min_per_game"),
            ("5v5 shots/game", "5on5", "SOG_pg"),
            ("5v5 individual xG/game", "5on5", "ixG_pg"),
            ("5v5 on-ice xGF/game", "5on5", "onIce_xGF_pg"),
            ("5v4 minutes/game", "5on4", "min_per_game"),
            ("5v4 on-ice xGF/game", "5on4", "onIce_xGF_pg"),
            ("All attempts/game", "all", "attempts_pg"),
            ("All primary assists", "all", "primary")):
            cells = [skaters[pid, w, strength] for w in ("prior10", "L10")]
            require(all(int(c["gp"]) == 10 and c["last"] < day for c in cells), "Incomplete skater split")
            trend.append([title] + [f"{float(c[field]):.2f}" for c in cells])
        matchup = []
        for name, strength, field, label in (
                (team, "5on5", "xGF60", "5v5 xGF"), (opp, "5on5", "xGA60", "5v5 xGA"),
                (team, "5on5", "SF60", "5v5 shots for"), (opp, "5on5", "SA60", "5v5 shots against"),
                (team, "5on4", "xGF60", "PP xGF"), (opp, "4on5", "xGA60", "PK xGA")):
            cells = [teams[name, w, strength] for w in PERIODS]
            require(all(c["last"] < day and (w == "season" or int(c["gp"]) == count)
                        for w, c, count in zip(PERIODS, cells, (0, 20, 10, 10, 5))), "Incomplete team split")
            matchup.append([name + " " + label] + [f"{float(c[field]):.2f}" for c in cells])
        pp, pk = special[team, "L10", "PP"], special[opp, "L10", "PK"]
        require(all(c["last"] < day and int(c["gp"]) == 10 for c in (pp, pk)), "Incomplete special teams")
        workload = (f"{team} scored on {pp['goals']} of {pp['opps']} power plays in its last 10 games. "
                    f"{opp} conceded {pk['goals']} goals in {pk['opps']} chances, a {float(pk['pct']):.1f}% kill. "
                    f"It gave up at least one in {pk['games_1plus']} of those 10 games.")
        odds = t["odds"]
        be = 100 / (1 + (odds/100 if odds > 0 else 100/abs(odds)))
        story = {k: leg[k] for k in ("player", "player_id", "game", "game_id", "market", "line")}
        story.update(id=t["id"], book=t["book"], price=odds, tag=r["tag"], origin=t["category"],
                     intro=t["rationale"], forms=forms, trend=trend, matchup=matchup,
                     sections=r["sections"] + [["Power plays and penalty kills", workload]],
                     price_text=f"{t['book']} {odds:+d} requires {be:.1f}% to break even. " + r["value"],
                     marketnote=r["risk"],
                     test=(f"The season check uses all {len(player['games'])} appearances through "
                           f"{player['games'][0]['gameDate']} against the same line. The last 10 and the prior "
                           "10 are disjoint. These rates describe past games. No historical odds or projected win rate were used."),
                     sources=[["NHL log", player["source"]], ["MoneyPuck", "https://moneypuck.com/data.htm"],
                              ["Price", t["source"]], ["Lines", r["lines"]],
                              ["Goalies", "https://www.dailyfaceoff.com/starting-goalies/" + day],
                              ["NHL schedule", "https://api-web.nhle.com/v1/schedule/" + day]],
                     log=[[g["gameDate"], g["opponentAbbrev"], g[col], g["toi"]] for g in player["games"][:20]])
        stories.append(story)
    return dict(date=day, locked_utc=lock["locked_utc"], written_utc=utcnow(), stories=stories)

def verify(folder, day, published=None):
    lock = check_lock(read(folder / "locks" / (day + ".json")), day, published)
    report = check_report(read(folder / "reports" / (day + ".json")), day, published)
    analysis = read(folder / "analysis" / (day + ".json"))
    if (folder / "rankings" / (day + ".json")).is_file():
        raw = read(folder / "rankings" / (day + ".json"))
        ranking = unpack(raw, day, published if "ticket_lock_utc" in raw else None)
        # A separately timestamped comparison can never become the original lock.
        linked = ranking.get("ticket_lock_utc")
        if linked is not None:
            require(linked == lock["locked_utc"] and _utc(ranking["created"]) <= _utc(linked),
                    "Post-lock or unrelated ranking")
            mark_tickets(ranking,lock["tickets"])
        for t in lock["tickets"] if linked else ():
            leg, = t["legs"]
            label = PROPS.get((leg["market"],leg["line"]))
            if label:
                require(any(r["locked"] and r["prop"] == label and r["id"] == leg["player_id"]
                            and r["game_id"] == leg["game_id"] and r["price"] == t["odds"]
                            and r["book"] == t["book"] and r["url"] == t["source"]
                            and _utc(r["observed"]) == _utc(leg["odds_utc"]) for r in ranking["rows"]),
                        "Ranked price does not match ticket")
    grades, totals = replay(empty_results(), {day: lock})
    require(totals[-1]["pending"] == len(lock["tickets"]), "Unexpected pregame outcome")
    refs, slips = evaluate(report)
    require(all(r["status"] == "PENDING" for r in refs.values()) and
            all(v == "Pending" for v in slips.values()), "Unexpected report grade")
    require(analysis["locked_utc"] == lock["locked_utc"] and analysis["date"] == day, "Wrong supplement")
    require(_utc(analysis["written_utc"]) >= _utc(lock["locked_utc"]), "Invalid supplement timestamp")
    if published:
        require(_utc(analysis["written_utc"]) <= _utc(published), "Analysis after publication")
    for t, s in zip(grades, analysis["stories"], strict=True):
        leg, = t["legs"]
        require(_utc(analysis["written_utc"]) < _utc(leg["start_utc"]), "Late analysis")
        require(s["id"] == t["id"] and s["price"] == t["odds"] and s["book"] == t["book"] and
                all(s[k] == leg[k] for k in ("player", "player_id", "game", "game_id", "market", "line")),
                "Wrong analysis")
    print(day, totals[-1]["pending"], "pending picks", len(refs), "props", slips)


def stage(plan, day, seal):
    from printcard import render
    from ssq_slate_view import slate_html
    root, players, draft, report, rows = prepare(plan, day)
    snapshot = read(root / "rankings.json")
    slate = unpack(snapshot,day,utcnow())
    out = HERE / "staged" / day
    out.parent.mkdir(parents=True, exist_ok=True)
    require(not out.exists() or not seal, "Existing staged card. Do not replace it.")
    with TemporaryDirectory(dir=out.parent) as scratch:
        folder = Path(scratch) / "ssq"
        lock = read(freeze(draft, folder))
        doc = read(freeze_report(report, folder))
        snapshot["ticket_lock_utc"] = lock["locked_utc"]
        (folder / "rankings").mkdir()
        (folder / "rankings" / (day + ".json")).write_text(
            json.dumps(snapshot, ensure_ascii=False, allow_nan=False, separators=(",",":"))+"\n",
            encoding="utf8",newline="\n")
        mark_tickets(slate,lock["tickets"])
        analysis = analysis_for(root, players, lock, rows)
        (folder / "analysis").mkdir()
        (folder / "analysis" / (day + ".json")).write_text(dump(analysis), encoding="utf8", newline="\n")
        for sub in ("analysis", "reports"):
            html = render(lock, doc, analysis, expanded=sub == "analysis")
            html = html.replace("</main>",slate_html(slate)+"</main>")
            require("<html" in html.lower() and all(t["legs"][0]["player"] in html for t in lock["tickets"]),
                    "Incomplete HTML")
            (folder / sub / (day + ".html")).write_text(html, encoding="utf8", newline="\n")
        verify(folder, day)
        check_starts(doc["tickets"], day)
        check_starts([{"legs":[g]} for g in slate["games"] if g["ranked"]],day)
        if seal:
            out.mkdir()
            folder.rename(out / "ssq")
            print("Sealed locally", lock["locked_utc"], out)
        else:
            print("Validation only. No publishable files saved.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("plan", type=Path)
    ap.add_argument("--seal", action="store_true", help="Create a new dated staging folder once")
    args = ap.parse_args()
    stage(read(args.plan), datetime.now(CT).date().isoformat(), args.seal)
