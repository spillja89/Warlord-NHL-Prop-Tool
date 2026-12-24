"""Discover recent exact-line player form across priced props, independent of moves."""
from datetime import date,datetime
from zoneinfo import ZoneInfo
from fractions import Fraction
import json,math

VERSION='hot-players-2026-12-02-v2'
MARKETS=('Points','Assists','PPP','Goal','SOG')

def number(value):
    if isinstance(value,bool):return None
    try:
        v=float(value);return v if math.isfinite(v) else None
    except (TypeError,ValueError,OverflowError):return None

def text(value):return '' if value is None or str(value).strip().lower() in {'nan','none','null'} else str(value).strip()

def player_id(value):
    v=number(value);return str(int(v)) if v is not None and v>0 and v.is_integer() else ''

def season_for(day):
    d=date.fromisoformat(str(day)[:10]);y=d.year if d.month>=7 else d.year-1
    return f'{y}-{str(y+1)[-2:]}'

def games(raw,day):
    """Preserve unknown game stats; do not turn partial windows into hot 7/7 records."""
    try:
        obj=json.loads(raw) if isinstance(raw,str) else raw
        if not isinstance(obj,dict) or obj.get('season')!=season_for(day) or not isinstance(obj.get('games'),list):return None
        cutoff=date.fromisoformat(str(day)[:10]);year=int(obj['season'][:4]);seen={}
        for g in obj['games']:
            if not isinstance(g,dict):continue
            try:d=date.fromisoformat(str(g.get('d','')))
            except ValueError:continue
            if not date(year,7,1)<=d<cutoff:continue
            z={}
            for f in ('g','a','s','pp'):
                v=number(g.get(f));z[f]=int(v) if v is not None and v>=0 and v.is_integer() else None
            z['toi']=text(g.get('toi'));z['d']=d.isoformat()
            if z['d'] in seen and any(seen[z['d']][f]!=z[f] for f in ('g','a','s','pp')):z.update({f:None for f in ('g','a','s','pp')})
            seen[z['d']]=z
        return [seen[d] for d in sorted(seen,reverse=True)]
    except (ValueError,TypeError,KeyError):return None

def windows(raw,market,line,day):
    gs=games(raw,day)
    if not gs:return None
    vals=[]
    for g in gs:
        v=g['g']+g['a'] if market=='Points' and g['g'] is not None and g['a'] is not None else None if market=='Points' else g[{'Goal':'g','Assists':'a','PPP':'pp','SOG':'s'}[market]]
        vals.append(v)
    out={'latest':gs[0]['d'],'season_games':len(gs),'dates':[g['d'] for g in gs[:20]]}
    for n in (5,10,20):
        sample=vals[:n];known=[v for v in sample if v is not None];hits=sum(v>line for v in known)
        out[f'L{n}']={'hits':hits,'games':len(sample),'known':len(known),'missing':len(sample)-len(known),'complete':len(sample)==n and len(known)==n,'rate':100*hits/len(known) if known else None,'average':sum(known)/len(known) if known else None}
    streak=0
    for v in vals:
        if v is None or v<=line:break
        streak+=1
    out['streak']=None if vals[0] is None else streak
    return out

def quotes(records):
    """Use each actually returned Over line and its best allowed book quote."""
    found={}
    for row in records:
        name=text(row.get('Player'));day=text(row.get('Date'))[:10];pid=player_id(row.get('Player_ID'));game=text(row.get('Game_ID')) or text(row.get('Game'));team=text(row.get('Team'))
        if not name:continue
        allowed=None
        try:
            policy=json.loads(row.get('Odds_Selected_Books')) if isinstance(row.get('Odds_Selected_Books'),str) else row.get('Odds_Selected_Books')
            if isinstance(policy,list) and policy:allowed={text(b).casefold() for b in policy}
        except (ValueError,TypeError):pass
        for market in MARKETS:
            for alias in (('Goal','ATG') if market=='Goal' else (market,)):
                for suffix in ('','_1','_2','_3','_4'):
                    line=number(row.get('BDL_'+alias+'_Line'+suffix));odds=number(row.get('BDL_'+alias+'_Odds'+suffix));book=text(row.get('BDL_'+alias+'_Book'+suffix))
                    if suffix=='' and line is None:
                        line=number(row.get(alias+'_Line'));odds=number(row.get(alias+'_Odds_Over'));book=text(row.get(alias+'_Book'))
                    if line is None or line<0 or odds is None or abs(odds)<100 or not book or (allowed is not None and book.casefold() not in allowed):continue
                    key=(day,game,pid or team+'|'+name,market,line)
                    if key not in found or odds>found[key]['odds']:
                        found[key]={'identity':key,'Player':name,'Player_ID':pid,'Team':team,'Date':day,'market':market,'line':line,'odds':odds,'book':book,'row':row}
    return list(found.values())

def matchup(row):
    game=text(row.get('Game'))
    if 'CT' in game and '·' in game:return game
    start=text(row.get('StartTimeUTC'))
    try:
        d=datetime.fromisoformat(start.replace('Z','+00:00'))
        if d.tzinfo is not None:return game+' · '+d.astimezone(ZoneInfo('America/Chicago')).strftime('%I:%M %p').lstrip('0')+' CT'
    except ValueError:pass
    local=text(row.get('StartTimeLocal')) or text(row.get('Time'))
    return game+' · '+(local+('' if 'CT' in local else ' CT') if local else 'Start time unavailable')

def display_form_log(row):
    """Use the original log first. Never assign a display supplement to Form_Log."""
    raw = row.get("Form_Log")
    cached = row.get("Display_Form_Log")
    if text(raw) and games(raw, text(row.get("Date"))[:10]):
        return raw
    if not isinstance(cached, str) or not cached:
        return None
    try:
        log = json.loads(cached)
        day = text(row.get("Date"))[:10]
        pid = player_id(row.get("Player_ID"))
        if (pid and log.get("player_id") == pid and log.get("as_of") == day
                and log.get("season") == season_for(day) and log.get("games")
                and all(g["d"] < day for g in log["games"])
                and games(cached, day)):
            return cached
    except (ValueError, TypeError, AttributeError, KeyError):
        pass
    return None


def attach_display_history(tracker, session, before_date, *, skater_report=None,
                           max_workers=3, seconds=15):
    """Capture official prior games for priced players after all move tags are frozen."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from time import monotonic
    from requests import RequestException
    day = date.fromisoformat(str(before_date)[:10]).isoformat()
    year = int(season_for(day)[:4])
    season = f"{year}{year+1}"
    records = tracker.to_dict("records")
    needed = {q["Player_ID"] for q in quotes(records)
              if q["Date"] == day and len(q["Player_ID"]) in (7, 8)
              and not text(display_form_log(q["row"]))}
    if not needed:
        return tracker
    limited = Event()
    deadline = monotonic() + seconds

    def fetch(pid):
        remaining = deadline - monotonic()
        if limited.is_set() or remaining < 0.1:
            return None
        try:
            response = session.get(
                f"https://api-web.nhle.com/v1/player/{pid}/game-log/{season}/2",
                timeout=min(5, remaining))
            if response.status_code == 429:
                limited.set()
                return None
            response.raise_for_status()
            payload = response.json()
            if "playerId" in payload and player_id(payload["playerId"]) != pid:
                return None
            log = official_form(payload, season, day)
            if not log["games"]:
                return None
            # Validate the season and preserve venue for the card's home/away split.
            venue = {g["gameDate"]: g.get("homeRoadFlag") for g in payload["gameLog"]
                     if str(g.get("gameId", "")).startswith(season[:4] + "02")}
            for g in log["games"]:
                g["h"] = venue[g["d"]]
            return json.dumps(dict(log, player_id=pid, as_of=day),
                              separators=(",", ":"), allow_nan=False)
        except (RequestException, ValueError, TypeError, KeyError, AttributeError):
            # Malformed or failed responses remain eligible for the page's live retry.
            return None

    try:
        from official_display_history import saved_logs
        found = saved_logs(needed, day, skater_report)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print(f"[Display history] Archive unavailable ({type(exc).__name__})")
        found = {}
    ids = sorted(needed - found.keys())
    if ids:
        with ThreadPoolExecutor(max_workers=min(3, max_workers)) as pool:
            found.update((pid, raw) for pid, raw in zip(ids, pool.map(fetch, ids)) if raw)
    out = tracker.copy()
    out["Display_Form_Log"] = [
        found.get(player_id(r.get("Player_ID")), "")
        if text(r.get("Date"))[:10] == day and not text(display_form_log(r))
        else r.get("Display_Form_Log", "")
        for r in records
    ]
    reason = " (NHL rate limit)" if limited.is_set() else ""
    print(f"[Display history] {len(found)}/{len(needed)} priced skater logs saved{reason}")
    return out


def scan(records,minimum=70,overrides=None,shot_lines=(2.5,3.5)):
    threshold=Fraction(str(minimum));assert 0<=threshold<=100
    # Filter exact shot lines before history qualification, counts and Inspect.
    # None is an explicit opt-in to all returned alternate lines.
    entries=[q for q in quotes(records) if q['market']!='SOG' or shot_lines is None or q['line'] in shot_lines]
    hot=[];pending=[];covered=0;players=set();checked_players=set();overrides=overrides or {}
    for q in entries:
        row=q['row'];key=(q['Date'],q['Player_ID'] or q['Team']+'|'+q['Player']);players.add(key)
        raw=overrides.get(key,display_form_log(row));form=windows(raw,q['market'],q['line'],q['Date'])
        if not form or not form['L10']['complete']:
            reason='No usable game log' if not form else 'Fewer than10 played games' if form['L10']['games']<10 else 'Missing stat inside L10'
            pending.append({**q,'reason':reason,'form':form});continue
        covered+=1;checked_players.add(key);s=form['L10']
        if Fraction(100*s['hits'],10)<threshold:continue
        odds=q['odds'];be=10000/(100+odds) if odds>0 else -100*odds/(100-odds)
        source = ('Official NHL supplement' if key in overrides else
                  'Saved pregame log' if games(row.get('Form_Log'), q['Date']) else 'Saved NHL display history')
        hot.append({**q,'form':form,'matchup':matchup(row),'BE':be,'L10_minus_BE':s['rate']-be,'history_source':source})
    hot.sort(key=lambda q:(MARKETS.index(q['market']),-q['form']['L10']['hits'],-(q['form']['L5']['rate'] or 0),-q['L10_minus_BE'],q['Player'],q['line']))
    return {'hot':hot,'pending':pending,'coverage':{'priced_props':len(entries),'complete_L10_props':covered,'unresolved_props':len(pending),'priced_players':len(players),'players_with_some_complete_L10':len(checked_players),'minimum':float(threshold)},'version':VERSION}

def supplement_candidates(records):
    """Fill history independently of the model's percentile shortlist/cap."""
    result={}
    for q in quotes(records):
        if not q['Player_ID']:continue
        gs=games(display_form_log(q['row']),q['Date'])
        if not gs or len(gs)<20 or any(g[f] is None for g in gs[:20] for f in ('g','a','s','pp')):
            result[q['Date'],q['Player_ID']]=(q['Player_ID'],q['Date'])
    return list(result.values())

def official_form(payload,season,day):
    """Validate official regular-season logs without dropping missing-stat games."""
    if not isinstance(payload,dict) or str(payload.get('seasonId'))!=str(season) or str(payload.get('gameTypeId'))!='2' or not isinstance(payload.get('gameLog'),list):raise ValueError('Unexpected official game-log response')
    gs=[]
    for g in payload['gameLog']:
        if not isinstance(g,dict):raise ValueError('Malformed official game')
        game_id=text(g.get('gameId'))
        if len(game_id)!=10 or game_id[4:6]!='02':continue
        played=date.fromisoformat(text(g.get('gameDate'))[:10]).isoformat()
        gs.append({'d':played,'g':g.get('goals'),'a':g.get('assists'),'s':g.get('shots'),'pp':g.get('powerPlayPoints'),'toi':g.get('toi'),'h':g.get('homeRoadFlag')})
    raw={'season':str(season)[:4]+'-'+str(season)[-2:],'games':gs}
    parsed=games(raw,day)
    if parsed is None:raise ValueError('Official history could not be validated')
    return {'season':raw['season'],'games':parsed}
