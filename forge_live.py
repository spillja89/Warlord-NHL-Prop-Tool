"""Forge profiles frozen December 19. No retroactive re-evaluation of saved moves."""
import io,json,logging,math,time,threading
from datetime import date,datetime,timezone
from concurrent.futures import ThreadPoolExecutor,wait
from functools import lru_cache
import pandas as pd
import requests

VERSION="forge-20261219-1"
RULES=[["Twin Spark","Assists",0.5,88,"Double_0<=0.38 & PPxGF_5>=0.41","Season multi-point rate ≤38% · L5 PP xGF/g ≥0.41"],["Siege Chorus","Assists",0.5,88,"E excl20 & K excl20 & W excl20","Season 5v5 SA/60 ≥26.9 · PK pressure and workload"],["Execution Rush","Goal",0.5,0,"I_F_highDangerShots_delta5>=0.4 & I_F_goals_0<=0.38 & EVmin_delta5<=0.9","L5 high-danger shots/g change ≥+0.4 · season goals/g ≤0.38 · 5v5 minutes change ≤+0.9"],["Arc Relay","Points",0.5,77,"pts_5<=1 & PPxGF_0>=0.58","L5 points/g ≤1 · season PP xGF/g ≥0.58"],["Double Volley","Points",1.5,80,"KHD_delta5<=-2.13 & EVSOG_delta5>=0.41","L5 opponent PK high-danger shots/60 change ≤−2.13 · L5 5v5 SOG/g change ≥+0.41"],["Barrage","SOG",2.5,0,"DSA_delta5>=1.9 & DGA_5>=3","L5 opponent 5v5 SA/60 change ≥+1.9 · L5 GA/60 ≥3"],["Siege Engine","SOG",2.5,0,"GSAx60_5<=0.41 & DGA_5>=3","Goalie L5 GSAx/60 ≤+0.41 · opponent L5 5v5 GA/60 ≥3"],["Storm Current","PPP",0.5,0,"SV_5<=0.89 & DHD_10>=2.05 & PPxGF_5>=0.45","Goalie L5 SV ≤.890 · opponent 5v5 L10 HD/60 ≥2.05 · L5 PP xGF/g ≥0.45"]]
HISTORY=[["Double_0<=0.38 & PPxGF_5>=0.41","Current",19,25,21,10.499,41.995,53.47,14],["Double_0<=0.38 & PPxGF_5>=0.41","Full",53,68,62,33.854,49.785,52.252,24],["E excl20 & K excl20 & W excl20","Current",19,24,18,9.681,40.339,56.028,18],["E excl20 & K excl20 & W excl20","Full",71,93,60,31.626,34.006,56.952,32],["I_F_highDangerShots_delta5>=0.4 & I_F_goals_0<=0.38 & EVmin_delta5<=0.9","Current",7,16,15,6.05,37.812,32.258,11],["I_F_highDangerShots_delta5>=0.4 & I_F_goals_0<=0.38 & EVmin_delta5<=0.9","Full",29,58,52,36.15,62.328,31.096,24],["pts_5<=1 & PPxGF_0>=0.58","Current",33,42,28,8.392,19.98,66.448,13],["pts_5<=1 & PPxGF_0>=0.58","Full",97,120,95,32.376,26.98,64.084,30],["KHD_delta5<=-2.13 & EVSOG_delta5>=0.41","Current",14,27,24,14.58,54,32.581,17],["KHD_delta5<=-2.13 & EVSOG_delta5>=0.41","Full",33,62,57,39.7,64.032,33.658,34],["SV_5<=0.89 & DHD_10>=2.05 & PPxGF_5>=0.45","Current",29,51,12,48.95,95.98,28.568,41],["SV_5<=0.89 & DHD_10>=2.05 & PPxGF_5>=0.45","Full",87,171,42,131.402,76.844,29.487,109],["DSA_delta5>=1.9 & DGA_5>=3","Current",19,27,19,6.187,22.913,55.604,19],["DSA_delta5>=1.9 & DGA_5>=3","Full",45,62,45,16.37,26.404,57.992,40],["GSAx60_5<=0.41 & DGA_5>=3","Current",30,44,30,8.459,19.225,56.219,23],["GSAx60_5<=0.41 & DGA_5>=3","Full",76,112,77,17.517,15.64,58.578,46]]
_URL="https://peter-tanner.com/moneypuck/downloads/seasonPlayersSummary/"
_COLS={
 "skaters":"gameId playerId gameDate situation icetime I_F_goals I_F_shotsOnGoal I_F_highDangerShots I_F_primaryAssists I_F_secondaryAssists OnIce_F_xGoals",
 "goalies":"gameId playerId gameDate situation icetime goals xGoals ongoal",
 "teams":"gameId team gameDate situation iceTime shotsOnGoalAgainst goalsAgainst xGoalsAgainst highDangerShotsAgainst"}
_pool=ThreadPoolExecutor(max_workers=4)
_lock=threading.Lock()
_pending={}
_log=logging.getLogger(__name__)

@lru_cache(maxsize=8)
def _source(kind,day,hour):
    if kind=="official":
        from pp_gamecenter_recovery import _history
        teams=tuple("ANA BOS BUF CAR CBJ CGY CHI COL DAL DET EDM FLA LAK MIN MTL NJD NSH NYI NYR OTT PHI PIT SEA SJS STL TBL TOR UTA VAN VGK WPG WSH".split())
        return list(_history(date.fromisoformat(day),teams,20262027))
    team=kind=="teams"
    url="https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_teams.csv" if team else _URL+kind+"/2026.zip"
    with requests.get(url,stream=True,timeout=(5,22)) as response:
        response.raise_for_status()
        if team:
            source=io.BytesIO()
            for i,line in enumerate(response.iter_lines(chunk_size=524288)):
                if not i or b",2026," in line[:14]:source.write(line+b"\n")
            source.seek(0)
        else:source=io.BytesIO(response.content)
        df=pd.read_csv(source,usecols=_COLS[kind].split(),compression=None if team else 'zip')
    return df[df.gameId.between(2026020001,2026029999)&(df.gameDate<int(day.replace('-','')))].sort_values('gameDate')

def sources(day,official=None):
    """Reuse this run's verified Gamecenter history without caching it for other slates."""
    supplied={'official':official} if official else {}
    kinds=[*_COLS] if supplied else [*_COLS,'official']
    key=(day,int(time.time()/3600))
    with _lock:
        for old in list(_pending):
            if old!=key and all(f.done() for f in _pending[old].values()):del _pending[old]
        jobs=_pending.setdefault(key,{})
        for kind in kinds:
            if kind not in jobs or jobs[kind].cancelled() or (jobs[kind].done() and jobs[kind].exception()):
                jobs[kind]=_pool.submit(_source,kind,*key)
        # A concurrent display lookup can already be fetching all 32 teams.
        # Don't wait for it or overwrite this run's verified history.
        jobs={kind:jobs[kind] for kind in kinds}
    done,_=wait(jobs.values(),timeout=35)
    for kind,job in jobs.items():
        if job not in done:
            _log.warning("Forge %s source timed out after 35s for %s",kind,day)
            continue
        try:
            supplied[kind]=job.result()
        except Exception as error:
            _log.warning("Forge %s source failed for %s (%s): %s",kind,day,type(error).__name__,error)
    return supplied

def features(src,day):
    out={};valid={}
    for gid,d,a,b,x,y in src.get('official',[]):
        if d>=day:continue
        for team,pp in [(a,y),(b,x)]:valid.setdefault(team,[]).append((d,gid,pp))
    for team,h in valid.items():
        h.sort()
        if len(h)>=10:
            out['w',team]={'W':sum(t[2][2] for t in h[-10:])>=2220 or sum(t[2][1] for t in h[-10:])>=31}
    for kind,df in src.items():
        if kind=='official':continue
        key='team' if kind=='teams' else 'playerId'
        for pid,g in df.groupby(key):
            if g.gameDate.max()>=int(day.replace('-','')):continue
            g=g.sort_values('gameDate')
            if g.duplicated(['gameId','situation']).any():continue
            z=g[g.situation=='all']
            if kind=='skaters':
                ev=g[g.situation=='5on5'];pp=g[g.situation=='5on4']
                if len(z)<10 or any(list(q.gameId)!=list(z.gameId) for q in (ev,pp)):continue
                pts=z.I_F_goals+z.I_F_primaryAssists+z.I_F_secondaryAssists
                delta=lambda s:s.iloc[-5:].mean()-s.iloc[-10:-5].mean()
                out['p',pid]=dict(dates=list(z.gameDate),double=(pts>=2).mean(),pts=pts.iloc[-5:].mean(),
                    goals=z.I_F_goals.mean(),hd=delta(z.I_F_highDangerShots),ev=delta(ev.icetime)/60,
                    shots=delta(ev.I_F_shotsOnGoal),pp=pp.OnIce_F_xGoals.mean(),pp5=pp.OnIce_F_xGoals.iloc[-5:].mean())
            elif kind=='goalies':
                v=z[z.icetime>0].tail(5)
                if len(v)==5 and v.ongoal.sum()>0:
                    out['g',pid]=dict(gp=len(z[z.icetime>0]),sv=1-v.goals.sum()/v.ongoal.sum(),gs=(v.xGoals.sum()-v.goals.sum())*3600/v.icetime.sum())
            else:
                ev=g[g.situation=='5on5'];pk=g[g.situation=='4on5']
                if len(ev)<10 or list(pk.gameId)!=list(ev.gameId):continue
                if pid in valid and [t[1] for t in valid[pid]]!=list(ev.gameId):continue
                def rate(q,k):
                    return q[k+'Against'].sum()*3600/q.iceTime.sum() if q.iceTime.sum()>0 else float('nan')
                def change(q,k):return rate(q.tail(5),k)-rate(q.iloc[-10:-5],k)
                out['t',pid]=dict(sa=rate(ev,'shotsOnGoal'),saChange=change(ev,'shotsOnGoal'),
                    ga=rate(ev.tail(5),'goals'),hd10=rate(ev.tail(10),'highDangerShots'),
                    ksa=rate(pk,'shotsOnGoal'),ksa10=rate(pk.tail(10),'shotsOnGoal'),
                    kx=rate(pk.tail(10),'xGoals'),khd=change(pk,'highDangerShots'),gp=len(ev))
    return out

def signals(p,t,g,w):
    n=float('nan')
    def val(x,k):return round(float(x.get(k,n)),7)
    return [
        val(p,'double')<=.38 and val(p,'pp5')>=.41,
        val(t,'sa')>=26.9 and (val(t,'ksa')>=52.8 or val(t,'ksa10')>=53.3 or val(t,'kx')>=7.82) and bool(w.get('W')),
        val(p,'hd')>=.4 and val(p,'goals')<=.38 and val(p,'ev')<=.9,
        val(p,'pts')<=1 and val(p,'pp')>=.58,
        val(t,'khd')<=-2.13 and val(p,'shots')>=.41,
        val(t,'saChange')>=1.9 and val(t,'ga')>=3,
        val(g,'gs')<=.41 and val(t,'ga')>=3,
        val(g,'sv')<=.89 and val(t,'hd10')>=2.05 and val(p,'pp5')>=.45]

def _num(v):
    try:
        x=float(v)
        if math.isfinite(x):return x
    except (TypeError,ValueError):pass
    return -999999

def matches(r,feat,day):
    from hot_players import quotes
    pid=_num(r.get('Player_ID'));opp=r.get('Opp')
    p=feat.get(('p',pid),{});g=feat.get(('g',_num(r.get('Opp_Goalie_ID'))),{})
    t=feat.get(('t',opp),{});w=feat.get(('w',opp),{})
    try:
        log=json.loads(r['Form_Log'])
        dates=sorted(int(x['d'].replace('-','')) for x in log['games'])
        if log['season']!='2026-27' or dates!=p.get('dates'):p={}
    except (TypeError,ValueError,KeyError,AttributeError):p={}
    if not w and _num(r.get('Opp_Team_GP'))!=t.get('gp'):t={}
    if _num(r.get('Opp_GP'))!=g.get('gp'):g={}
    prices={(q['market'],q['line']):q for q in quotes([r])}
    found=[]
    for hit,(name,m,line,floor,_,_) in zip(signals(p,t,g,w),RULES):
        if not hit or (m,line) not in prices:continue
        if m!='PPP' and (str(r.get('Matrix_'+m))!='Green' or (floor and _num(r.get('Conf_'+m))<floor)):continue
        q=prices[m,line]
        found.append([name,m,line,q['odds'],q['book']])
    return found

def capture(frame,day,official=None):
    now=datetime.now(timezone.utc)
    from zoneinfo import ZoneInfo
    if day!=now.astimezone(ZoneInfo('America/Chicago')).date().isoformat() or not '2026-12-19'<=day<'2027-05-01' or frame.empty:return frame
    src=sources(day,official=official);feat=features(src,day)
    stamp=pd.Timestamp.now(tz='UTC')
    vals=[]
    for r in frame.to_dict('records'):
        start=pd.to_datetime(r.get('StartTimeUTC'),utc=True,errors='coerce')
        checked=pd.to_datetime(r.get('Odds_Checked_UTC'),utc=True,errors='coerce')
        try:
            if str(r.get('Date'))[:10]!=day or not checked<=stamp<start:vals.append('');continue
            vals.append(json.dumps(matches(r,feat,day),separators=(',',':')))
        except (TypeError,ValueError,KeyError):vals.append('')
    return frame.assign(Forge_Version=VERSION,Forge_UTC=stamp.isoformat(),Forge_Matches=vals,
                        Forge_Sources=','.join(sorted(src)))

def saved(r):
    if r.get('Forge_Version')!=VERSION:return []
    try:
        when=pd.to_datetime(r.get('Forge_UTC'),utc=True,errors='coerce')
        start=pd.to_datetime(r.get('StartTimeUTC'),utc=True,errors='coerce')
        if not when<start:return []
        values=json.loads(r['Forge_Matches'])
        known={x[0]:x[1:3] for x in RULES}
        return [x for x in values if isinstance(x,list) and len(x)==5 and known.get(x[0])==x[1:3]
                and isinstance(x[3],(int,float)) and math.isfinite(x[3]) and abs(x[3])>=100]
    except (KeyError,TypeError,ValueError):return []

def returns(frame):
    plays={}
    if 'Forge_Version' not in frame:return []
    for r in frame.loc[frame.Forge_Version.eq(VERSION)].to_dict('records'):
        if r.get('Grade_Status')!='FINAL':continue
        for name,m,line,price,_ in saved(r):
            actual=_num(r.get('Actual_'+m))
            pid=_num(r.get('Resolved_Player_ID'))
            if actual<0 or pid<=0:continue
            win=actual>line
            pay=price/100 if price>0 else -100/price
            plays[(r['Date'],r['Game_ID'],pid,name)]=(win,pay if win else -1,100/(1+pay))
    out=[]
    for name,*_ in RULES:
        keys=[k for k in plays if k[-1]==name]
        if not keys:continue
        hits,units,be=map(sum,zip(*(plays[k] for k in keys)))
        n=len(keys)
        out.append({'Move':name,'Record':f'{hits}/{n}','Hit':f'{hits/n:.1%}','BE':f'{be/n:.1f}%',
                    'Players':len({k[2] for k in keys}),'Games':len({k[1] for k in keys}),
                    'Units':round(units,2),'ROI':f'{units/n:+.1%}'})
    return out

def render(st,frame):
    now=pd.Timestamp.now(tz='UTC')
    day=now.tz_convert('America/Chicago').date().isoformat()
    if not '2026-12-19'<=day<'2027-05-01':return
    groups={}
    records={r[0]:r for r in RULES}
    info={(h[0],h[1]):h[2:] for h in HISTORY}
    gaps=set()
    for r in frame.to_dict('records'):
        if str(r.get('Date'))[:10]!=day:continue
        if not now<pd.to_datetime(r.get('StartTimeUTC'),utc=True,errors='coerce'):continue
        gaps.update({'skaters','teams','goalies','official'}-set(str(r.get('Forge_Sources')).split(',')))
        for name,m,line,price,book in saved(r):
            k=(r.get('Game_ID'),r.get('Player_ID'),m,line)
            groups.setdefault(k,[]).append((name,price,book,r))
    st.subheader(f'⚒ Forge · {len(groups)} pregame matches')
    st.caption('Eight moves · saved prices · historical results through Dec 18, 2026. Multiple moves on one prop count as one card. Historical rates are not player probabilities.')
    if gaps:st.warning('Incomplete Forge sources · '+', '.join(sorted(gaps))+'. Some matches may be unavailable.')
    if not groups:st.caption('No qualifying pregame matches in this snapshot.')
    def priority(x):
        h,n,*_=info[records[x[0]][4],'Full']
        return h/n,n
    for group in sorted(groups.values(),key=lambda a:max(map(priority,a)),reverse=True):
        name,price,book,r=max(group,key=priority)
        _,m,line,floor,key,why=records[name]
        h,n,games,units,roi,be,players=info[key,'Full']
        with st.container(border=True):
            st.write(f"**{r.get('Player')} · Over {line} {m} · {price:+.0f}** · {book}")
            st.caption(str(r.get('Game',''))+' · Book break-even '+format(1/(1+(price/100 if price>0 else -100/price)),'.1%'))
            st.write(f'**{name}** · {h:.0f}/{n:.0f} · {h/n:.1%} · {units:+.2f}u · {roi:+.1f}% ROI')
            st.caption(why)
            if m=="PPP":st.markdown(pp_panel(r),unsafe_allow_html=True)
            with st.expander('Inspect · conditions, recent results and other matches'):
                for move,*_ in sorted(group,key=priority,reverse=True):
                    _,market,_,floor,key,why=records[move]
                    gate='' if market=='PPP' else ('Green · '+(f'confidence ≥{floor} · ' if floor else ''))
                    st.write('**'+move+'** · '+gate+why)
                    if move=='Siege Chorus':
                        st.caption('4v5 shots allowed/60 ≥52.8 season or ≥53.3 L10 or L10 xGA/60 ≥7.82. L10 PK minutes/game ≥3.7 or times shorthanded/game ≥3.1.')
                    for sec,title in [('Full','Full'),('Current','Nov 27–Dec 18')]:
                        h,n,games,units,roi,be,players=info[key,sec]
                        st.caption(f'{title} · {h:.0f}/{n:.0f} · {h/n:.1%} · BE {be:.1f}% · {players:.0f} players · {games:.0f} games · {units:+.2f}u · {roi:+.1f}% ROI')
    st.caption('Source · MoneyPuck.com and NHL game reports. Changes compare the last five appearances with the previous five. Missing inputs skip the affected move.')

# Display only. These summaries are never passed to matches, capture or ranking.
def _pp_windows(src,day):
    players,teams,official={},{},{}
    stop=int(day.replace('-',''))
    for kind in ('skaters','teams'):
        df=src.get(kind)
        if df is None:continue
        df=df[df.gameId.between(2026020001,2026029999)&(df.gameDate<stop)]
        if kind=='skaters':
            for pid,g in df[df.situation=='5on4'].groupby('playerId'):
                h=g.sort_values('gameDate')
                if h.gameDate.duplicated().any() or h.gameId.duplicated().any():continue
                v=h.OnIce_F_xGoals
                players[pid]=(list(h.gameDate),[v.tail(n).mean(skipna=False) if len(v)>=n else None for n in (20,10,5)])
        else:
            # Opposing 4v5 xGA is the attacking side's 5v4 xGF in the same game.
            pk=df[df.situation=='4on5']
            pairs=pk.merge(pk,on=['gameId','gameDate'],suffixes=('','_other'))
            pairs=pairs[pairs.team!=pairs.team_other]
            for code,g in pairs.groupby('team'):
                h=g.sort_values('gameDate')
                if h.gameId.duplicated().any() or h.gameDate.duplicated().any():continue
                for side,suffix in [('PP','_other'),('PK','')]:
                    rates=[]
                    for n in (20,10,5):
                        z=h.tail(n)
                        secs=z['iceTime'+suffix].sum(skipna=False)
                        xg=z['xGoalsAgainst'+suffix].sum(skipna=False)
                        rates.append(3600*xg/secs if len(z)==n and secs>0 else None)
                    teams[code,side]=(len(h),rates)
    for gid,d,a,b,x,y in src.get('official',[]):
        if d<day:
            official.setdefault(a,[]).append((d,gid,y))
            official.setdefault(b,[]).append((d,gid,x))
    return players,teams,official

@lru_cache(maxsize=2)
def _pp_display_source(day,hour):
    return _pp_windows(sources(day),day)

def pp_panel(row):
    from html import escape
    day=str(row.get('Date',''))[:10]
    team,opp=str(row.get('Team','')),str(row.get('Opp',''))
    players,teams,official={},{},{}
    if '2026-09-29'<=day<'2027-05-01':
        try:
            players,teams,official=_pp_display_source(day,int(time.time()/3600))
        except Exception:
            # A source outage must leave the saved values and the card usable.
            pass
    def number(x):
        v=_num(x)
        return v if v>=0 else None
    dates,values=players.get(_num(row.get('Player_ID')),([],[]))
    try:
        log=json.loads(row.get('Form_Log'))
        if log['season']!='2026-27' or sorted(int(x['d'].replace('-','')) for x in log['games'])!=dates:
            values=[]
    except (KeyError,TypeError,ValueError):values=[]
    player=[number(row.get('PP_OnIce_xG_per_game'))]
    for i,n in enumerate((20,10,5)):
        key=f'PP_OnIce_xG_L{n}'
        v=number(row.get(key+'_per_game'))
        if row.get(key+'_Status','Ready')!='Ready' or _num(row.get(key+'_Games',n))!=n:v=None
        player.append(v if v is not None else number(values[i]) if values else None)
    def side(code,mode,gp,base):
        count,rates=teams.get((code,mode),(None,[]))
        return [number(row.get(base))]+([number(v) for v in rates] if count==_num(row.get(gp)) else [None]*3)
    attack=side(team,'PP','Team_GP','Team_PP_xGF60')
    defense=side(opp,'PK','Opp_Team_GP','Opp_PK_xGA60')
    def fmt(x,d):
        return '—' if x is None else f'{x:.{d}f}'
    def line(label,vals,d=2):
        return '<span style="text-align:left">'+escape(label)+'</span>'+''.join('<strong>'+fmt(x,d)+'</strong>' for x in vals)
    delta=player[2]/player[0]-1 if player[0] and player[2] is not None else None
    trend='—' if delta is None else ('↑ ' if delta>0 else '↓ ' if delta<0 else '')+f'{delta:+.1%}'
    hist=sorted(official.get(opp,[]))
    pk=[None]*4
    hits='—'
    if len(hist)==_num(row.get('Opp_Team_GP')) and len(set(x[1] for x in hist))==len(hist):
        for i,n in enumerate((len(hist),20,10,5)):
            if n and len(hist)>=n:
                goals=sum(x[2][0] for x in hist[-n:])
                chances=sum(x[2][1] for x in hist[-n:])
                if chances:pk[i]=100*(1-goals/chances)
                if n==10:hits=str(sum(x[2][0]>0 for x in hist[-10:]))+'/10'
    return (
        '<div style="border:1px solid #8296b877;border-radius:10px;padding:10px;margin:10px 0;line-height:1.55">'
        '<div style="font-size:13px;font-weight:700">PP on-ice xG/game · L10 vs season '+trend+'</div>'
        '<div style="display:grid;grid-template-columns:minmax(0,1.9fr) repeat(4,minmax(0,1fr));gap:4px;text-align:right;font-size:clamp(10px,2.6vw,13px)">'
        '<span></span><span>Season</span><span>L20</span><span>L10</span><span>L5</span>'
        +line('Player on ice',player,3)+line(team+' PP xGF/60',attack)+line(opp+' PK xGA/60',defense)
        +line(opp+' PK %',pk,1)+'</div><div style="font-size:12px;margin-top:5px">'
        +escape(opp)+' allowed 1+ PP goal · '+hits+' last 10</div>'
        '<div style="font-size:11px;opacity:.82">5v4 offense · 4v5 defense · NHL PK across all strengths · — unavailable</div></div>')
