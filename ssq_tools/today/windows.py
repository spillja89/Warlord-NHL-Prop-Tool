"""Pregame-only SSQ research. Never creates tickets, prices or board records.

Run from any folder with Python and requests:
  python windows.py --date 2026-12-20 --player DAL:8480027
  python windows.py --date 2026-12-20 --draft path/to/draft.json
  python windows.py --date 2026-12-20 --all-skaters

Each run uses new NHL data. MoneyPuck source files are reused within the UTC
day only after a successful freshness check, and exact-window joins to NHL data.
Credit MoneyPuck.com for expected goals and strength-specific stats.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path
from zipfile import ZipFile
import requests

ROOT = Path(__file__).resolve().parent
NHL = "https://api-web.nhle.com/v1/"
MP_TEAM = "https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_teams.csv"
MP_SKATER = "https://peter-tanner.com/moneypuck/downloads/seasonPlayersSummary/skaters/{}.zip"


def now():
    return datetime.now(timezone.utc)


def get(url, **kwargs):
    for i in range(3):
        try:
            r = requests.get(url, timeout=(6, 45), **kwargs)
            if r.status_code != 304:
                r.raise_for_status()
            return r
        except requests.RequestException:
            if i == 2:
                raise
            time.sleep(1 + i)


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def mp_download(year, source):
    path = ROOT / f"mp_{source}_{year}.{'zip' if source == 'skaters' else 'csv'}"
    meta = path.with_suffix(".source.json")
    url = MP_SKATER.format(year) if source == "skaters" else MP_TEAM
    headers = {}
    if meta.exists() and path.exists():
        previous = json.loads(meta.read_bytes())
        if (previous["url"] == url and previous["retrieved"][:10] == now().date().isoformat()
                and previous.get("modified")
                and previous["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()):
            headers["If-Modified-Since"] = previous["modified"]
    response = get(url, headers=headers)
    if response.status_code == 304:
        require(bool(headers), "Unexpected cache response")
        return path, previous
    buf = response.content
    if source == "skaters":
        with ZipFile(io.BytesIO(buf)) as archive:
            require(f"{year}.csv" in archive.namelist(), "Unexpected skater archive")
    else:
        require(buf.startswith(b"team,season,") and str(year).encode() in buf,
                "Unexpected team data")
    info = {"url": url, "retrieved": now().isoformat(), "modified": response.headers.get("Last-Modified"),
            "sha256": hashlib.sha256(buf).hexdigest(), "bytes": len(buf)}
    path.write_bytes(buf)
    write(meta, info)
    return path, info


LINES = {"G": ("goals", 1), "A": ("assists", 1), "P": ("points", 1), "P2": ("points", 2),
         "PPP": ("powerPlayPoints", 1), "SOG3": ("shots", 3), "A2": ("assists", 2),
         "SOG2": ("shots", 2), "SOG4": ("shots", 4), "SOG5": ("shots", 5)}


def ratio(a, b):
    return round(a/b, 5) if b else None


def windows(rows):
    yield "season", rows
    for label, offset, n in [("L20",0,20), ("prior10",10,10), ("L10",0,10),
                              ("prior5",5,5), ("L5",0,5)]:
        if len(rows) >= offset+n:
            yield label, rows[offset:offset+n]


def metric(games):
    n = len(games)
    result = {"gp": n, "first": games[-1]["gameDate"], "last": games[0]["gameDate"]}
    for prop,(column, threshold) in LINES.items():
        hits = sum(g[column] >= threshold for g in games)
        result[prop] = f"{hits}/{n}"
    for name in ("goals","assists","points","shots","powerPlayPoints","powerPlayGoals"):
        result[name+"_per_game"] = ratio(sum(g[name] for g in games),n)
    result["toi_min_per_game"] = ratio(sum(g["seconds"] for g in games),60*n)
    return result



def mp_rows(path, tables, key, day, year, fields):
    def process(stream):
        for row in csv.DictReader(stream):
            if row["season"] != str(year) or row["gameDate"] >= day.replace("-", ""):
                continue
            game, sit = int(row["gameId"]), row["situation"]
            if not str(game).startswith(f"{year}02"):
                continue
            who = int(row[key]) if key == "playerId" else row[key]
            if who not in tables or sit not in ("all", "5on5", "5on4", "4on5"):
                continue
            entry = tables[who][game]
            require(sit not in entry, f"Duplicate {who} {game} {sit}")
            values = {k:float(row[col]) for k,col in fields.items()}
            require(all(math.isfinite(v) and v >= 0 for v in values.values()),"Bad strength data")
            entry[sit] = values
            for k in ("gameDate", "playerTeam", "opposingTeam"):
                require(entry.setdefault(k, row[k]) == row[k], "MoneyPuck identity mismatch")
    if key == "playerId":
        with ZipFile(path) as z, z.open(f"{year}.csv") as raw, io.TextIOWrapper(raw,encoding="utf-8-sig") as f:
            process(f)
    else:
        with path.open(encoding="utf-8-sig") as f:
            process(f)


def split_summary(games, data, configurations):
    for label, group in windows(games):
        for sit in configurations:
            partial = [data.get(g["gameId"],{}).get(sit) for g in group]
            if not group or not all(partial):
                continue
            totals = {k:round(sum(v[k] for v in partial),5) for k in partial[0]}
            yield {"window": label, "strength":sit, "gp":len(group),
                   "first":group[-1]["gameDate"],"last":group[0]["gameDate"],
                   "min_per_game":ratio(totals["sec"],60*len(group)),
                   **totals,
                   **{k+"_pg":ratio(v,len(group)) for k,v in totals.items() if k!="sec"},
                   **{k+"60":ratio(v*3600,totals["sec"]) for k,v in totals.items() if k!="sec"}}


def check_matches(data, rows):
    for g in rows:
        rec = data.get(g["gameId"])
        if rec:
            require((rec["gameDate"],rec["playerTeam"],rec["opposingTeam"]) ==
                    (g["gameDate"].replace("-",""),g["teamAbbrev"],g["opponentAbbrev"]),
                    f"NHL/MP mismatched game {g['gameId']}")


def skater_splits(path,day,year,players,dest):
    mp={i:defaultdict(dict) for i in players}
    mp_rows(path,mp,"playerId",day,year,{
        "sec":"icetime", "ixG":"I_F_xGoals", "SOG":"I_F_shotsOnGoal", "attempts":"I_F_shotAttempts",
        "unblocked":"I_F_unblockedShotAttempts", "G":"I_F_goals", "primary":"I_F_primaryAssists",
        "secondary":"I_F_secondaryAssists", "P":"I_F_points", "onIce_xGF":"OnIce_F_xGoals",
        "onIce_GF":"OnIce_F_goals"})
    check=[]
    output=[]
    for pid,p in players.items():
        d, games = mp[pid],p["games"]
        check_matches(d,games)
        extra = set(d) - {g["gameId"] for g in games}
        for gid in sorted(extra):
            if d[gid].get("all",{}).get("sec",0)>0:
                raise ValueError(f"Player {pid} has game {gid} on MoneyPuck missing from NHL log")
        for g in games:
            game=g["gameId"]
            a=d.get(game,{}).get("all")
            if not a:
                check.append([pid,game,"missing strength data"])
                continue
            if (a["G"],a["SOG"],a["P"],a["primary"]+a["secondary"]) != (g["goals"],g["shots"],g["points"],g["assists"]):
                check.append([pid,game,"MP and NHL differ, use NHL actuals"])
        output.extend({"name":p["name"],"id":pid,"team":p["team"],**rec}
                      for rec in split_summary(games,d,("all","5on5","5on4")))
    write(dest/"skater_games.json",mp)
    write(dest/"skater_checks.json",check)
    as_csv(dest/"skater_splits.csv", output)
    print("Player splits",len(output),"NHL vs MP notes",check[:8],flush=True)


def schedules(clubs,day,season,dest):
    def fetch(team):
        res=get(NHL+f"club-schedule-season/{team}/{season}").json()
        games=[]
        for g in res["games"]:
            if g["gameType"]!=2 or g["gameDate"]>=day or g.get("gameScheduleState") in ("CNCL","PPD"):
                continue
            require(g["season"]==season and g["gameState"] in ("FINAL","OFF"),"Unfinished prior game")
            a,b=g["awayTeam"]["abbrev"],g["homeTeam"]["abbrev"]
            require(team in (a,b), f"Unexpected club on {team} schedule")
            games.append(dict(gameDate=g["gameDate"],gameId=g["id"],teamAbbrev=team,
                              opponentAbbrev=b if team==a else a,away=a,home=b))
        require(games and len(games)==len({g["gameId"] for g in games}),"Invalid team schedule")
        return sorted(games,key=lambda g:g["gameDate"],reverse=True)
    with ThreadPoolExecutor(5) as pool:
        byclub=dict(zip(clubs,pool.map(fetch,clubs)))
    write(dest/"team_schedules.json",byclub)
    return byclub


def team_splits(path,day,year,byclub,dest):
    mp={t:defaultdict(dict) for t in byclub}
    mp_rows(path,mp,"team",day,year,{"sec":"iceTime","SF":"shotsOnGoalFor","SA":"shotsOnGoalAgainst",
            "GF":"goalsFor","GA":"goalsAgainst","xGF":"xGoalsFor","xGA":"xGoalsAgainst"})
    output=[]
    missing=[]
    for team,games in byclub.items():
        check_matches(mp[team],games)
        missing.extend((team,g["gameId"],sit) for g in games for sit in ("5on5","5on4","4on5")
                       if sit not in mp[team].get(g["gameId"],{}))
        output.extend({"team":team,**rec} for rec in split_summary(games,mp[team],("5on5","5on4","4on5")))
    write(dest/"team_games.json",mp)
    write(dest/"team_missing.json",missing)
    as_csv(dest/"team_splits.csv",output)
    print("Team splits",len(output),"Missing",missing[:8],flush=True)


def advanced(day,season,dest,data):
    year=season//10000
    clubs=sorted({t for p in data.values() for t in (p["team"],p["opponent"])})
    sources={}
    with ThreadPoolExecutor(3) as pool:
        schedules_job=pool.submit(schedules,clubs,day,season,dest)
        team_source=pool.submit(mp_download,year,"teams")
        path,sources["skaters"]=mp_download(year,"skaters")
        skater_splits(path,day,year,data,dest)
        teams=schedules_job.result()
        path,sources["teams"]=team_source.result()
        team_splits(path,day,year,teams,dest)
    write(dest/"sources.json",{"generated":now().isoformat(),"cutoff_exclusive":day,
          "credit":"MoneyPuck.com for strength data, NHL.com for official player logs and schedules",
          **sources})
    pp_summary(teams,season,dest)


def pp_summary(teams,season,dest):
    """Strict joins to official schedule. An optional verified historical cache
    reduces public requests. All game IDs or dates absent from it are refetched.
    """
    baseline=ROOT.parent.parent / "pp-pk-recovery-2026-12-18/candidate/pp_official_game_history.json"
    known={}
    if baseline.is_file() and hashlib.sha256(baseline.read_bytes()).hexdigest()=="a54fda4fa30bf83538a7228e408383886318eca46adb8e994c3ec19c41cabbb9":
        stored=json.loads(baseline.read_bytes())
        if stored["season"]==season:
            known={tuple(row[:4]):[v[:2] for v in row[4:6]] for row in stored["games"]}
    def key(g):
        return (g["gameId"],g["gameDate"],g["away"],g["home"])
    def fetch(item):
        if item in known:
            return known[item]
        row=get(NHL+f"gamecenter/{item[0]}/right-rail").json()
        stat,=[s for s in row["teamGameStats"] if s["category"]=="powerPlay"]
        data=[list(map(int,stat[v].split("/"))) for v in ("awayValue","homeValue")]
        return data
    keys=sorted({key(g) for club in teams.values() for g in club})
    require(len(keys)==len({k[0] for k in keys}),"Conflicting schedule IDs")
    with ThreadPoolExecutor(5) as pool:
        results=dict(zip(keys,pool.map(fetch,keys)))
    captures=[]
    for item,values in results.items():
        require(len(values)==2 and all(0<=goals<=chances for goals,chances in values),
                f"Invalid power-play data for {item[0]}")
        captures.append([*item,*values,"NHL archive" if item in known else "NHL right-rail"])
    write(dest/"official_pp_games.json",captures)
    output=[]
    for team,games in teams.items():
        for label,group in windows(games):
            for side in ("PP","PK"):
                pairs=[results[key(g)][(team!=g["away"]) ^ (side=="PK")] for g in group]
                goals=sum(x[0] for x in pairs)
                opps=sum(x[1] for x in pairs)
                n=len(group)
                output.append(dict(team=team,window=label,side=side,gp=n,first=group[-1]["gameDate"],
                    last=group[0]["gameDate"],goals=goals,opps=opps,opps_pg=ratio(opps,n),
                    pct=ratio(100*(goals if side=="PP" else opps-goals),opps),
                    games_1plus=sum(g>=1 for g,o in pairs),games_2plus=sum(g>=2 for g,o in pairs),
                    zero_chances=sum(o==0 for g,o in pairs)))
    as_csv(dest/"official_pp.csv",output)
    print("NHL PP and PK",len(output),"windows",len(keys),"games",flush=True)


def as_csv(path, records):
    records=list(records)
    if not records:
        return
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def official(day, season, dest, players, full=False):
    slate = get(NHL+"score/"+day).json()
    write(dest / "schedule.json",slate)
    eligible = {}
    for g in slate["games"]:
        if g["gameDate"] != day or g["gameType"] != 2 or g["gameState"] not in ("PRE","FUT"):
            continue
        if g.get("gameScheduleState") in ("CNCL","PPD") or datetime.fromisoformat(g["startTimeUTC"]) <= now():
            continue
        away, home = g["awayTeam"]["abbrev"],g["homeTeam"]["abbrev"]
        for team, opponent, venue in [(away,home,"R"),(home,away,"H")]:
            require(team not in eligible,"Ambiguous slate team "+team)
            eligible[team] = {"team": team, "opponent": opponent, "venue": venue, "game":away+"@"+home,
                              "game_id": g["id"], "start_utc":g["startTimeUTC"]}
    clubs = sorted(eligible if full else set(players.values()))
    require(clubs and set(clubs) <= eligible.keys(), "No eligible pregame found for "+repr(set(clubs)-eligible.keys()))
    def roster(team):
        body=get(NHL+"roster/"+team+"/current").json()
        write(dest/("roster_"+team+".json"),body)
        return {r["id"]:r["firstName"]["default"]+" "+r["lastName"]["default"]
                for section in ("forwards","defensemen") for r in body[section]}
    with ThreadPoolExecutor(5) as pool:
        rosters=dict(zip(clubs,pool.map(roster,clubs)))
    if full:
        players={pid:t for t,names in rosters.items() for pid in names}
    def player(pid):
        t=players[pid]
        require(pid in rosters[t],f"{pid} not on active roster for {t}")
        url=NHL+f"player/{pid}/game-log/{season}/2"
        raw=get(url).json()
        require((raw["seasonId"],raw["gameTypeId"])==(season,2),"Wrong player season")
        write(dest/f"player_{pid}.json",raw)
        games=sorted([g for g in raw["gameLog"] if g["gameDate"]<day],
                     key=lambda g:g["gameDate"], reverse=True)
        require(len(games)==len({g["gameId"] for g in games}),"Duplicate official player game")
        for g in games:
            require(g["points"]==g["goals"]+g["assists"] and 0<=g["powerPlayPoints"]<=g["points"]
                    and g["shots"]>=0 and str(g["gameId"]).startswith(str(season//10000)+"02"),
                    f"Inconsistent player game {pid} {g['gameId']}")
            mins,secs=map(int,g["toi"].split(":"))
            g["seconds"]=mins*60+secs
        parts=dict(windows(games)) if games else {}
        venue=[g for g in games if g["homeRoadFlag"]==eligible[t]["venue"]]
        if venue:
            parts["venue"]=venue
        return {"name":rosters[t][pid],"id":pid,**eligible[t],"source":url,
                "form":{k:metric(v) for k,v in parts.items()},"games":games}
    with ThreadPoolExecutor(5) as pool:
        result=dict(zip(players,pool.map(player,players)))
    write(dest/"players.json",result)
    as_csv(dest/"form.csv",({"name":p["name"],"team":p["team"],"opp":p["opponent"],"window":k,**m}
         for p in result.values() for k,m in p["form"].items()))
    for p in result.values():
        print(p["name"],p["game"],p["form"].get("L10",{}), flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date",type=date.fromisoformat,required=True)
    parser.add_argument("--player",action="append",default=[],help="e.g. DAL:8480027")
    parser.add_argument("--draft",type=Path)
    parser.add_argument("--all-skaters",action="store_true")
    parser.add_argument("--official-only",action="store_true")
    args=parser.parse_args()
    players={}
    pairs=[pair.split(":") for pair in args.player]
    if args.draft:
        pairs.extend((l["team"],l["player_id"]) for t in json.loads(args.draft.read_bytes())["tickets"]
                     for l in t["legs"])
    for team,pid in pairs:
        require(re.fullmatch("[A-Z]{3}",team) and int(pid)>0,"Invalid NHL team or player")
        require(players.setdefault(int(pid),team)==team,"Conflicting player teams")
    day=args.date.isoformat()
    year=args.date.year-(args.date.month<7)
    season=year*10000+year+1
    dest=ROOT/day
    dest.mkdir(parents=True,exist_ok=True)
    manifest={"day":day,"started_utc":now().isoformat(),"official_only":args.official_only,
              "state":"incomplete"}
    write(dest/"run.json",manifest)
    data=official(day,season,dest,players,args.all_skaters)
    files=["form.csv","players.json","schedule.json"]
    if not args.official_only:
        advanced(day,season,dest,data)
        files.extend(["skater_splits.csv","team_splits.csv","official_pp.csv","skater_checks.json",
                      "team_missing.json","sources.json","official_pp_games.json","team_schedules.json"])
    require(all(now()<datetime.fromisoformat(p["start_utc"]) for p in data.values()),
            "Puck drop passed before data collection finished")
    manifest.update(state="complete",finished_utc=now().isoformat(),
                    players={pid:p["name"] for pid,p in data.items()},
                    files={f:hashlib.sha256((dest/f).read_bytes()).hexdigest() for f in files})
    write(dest/"run.json",manifest)


if __name__=="__main__":
    main()
