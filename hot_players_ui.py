"""Public read-only Hot Players page; never attaches overrides to the model tracker."""
from concurrent.futures import ThreadPoolExecutor,as_completed,TimeoutError
from datetime import datetime
from zoneinfo import ZoneInfo
import json,threading
import pandas as pd
import requests
import streamlit as st
from hot_players import MARKETS,scan,quotes,windows,number,text,supplement_candidates,official_form,display_form_log

_thread=threading.local()
LABELS={'Points':'Points','Assists':'Assists','PPP':'Power-play points','Goal':'Goals','SOG':'Shots'}

@st.cache_data(ttl=3600,max_entries=1500,show_spinner=False)
def official_player_log(pid,day):
    year=int(day[:4]) if int(day[5:7])>=7 else int(day[:4])-1;season=str(year)+str(year+1)
    if not str(pid).isdigit() or not 7<=len(str(pid))<=8:raise ValueError('No official player ID')
    if not getattr(_thread,'session',None):_thread.session=requests.Session()
    url=f'https://api-web.nhle.com/v1/player/{pid}/game-log/{season}/2'
    response=_thread.session.get(url,timeout=(3,5));response.raise_for_status()
    # Exceptions are deliberately not cached as an empty successful history.
    return official_form(response.json(),season,day)

def supplement(records,provider=official_player_log,seconds=30):
    jobs=supplement_candidates(records);found={};failed=[];pool=ThreadPoolExecutor(max_workers=8)
    futures={pool.submit(provider,pid,day):(pid,day) for pid,day in jobs}
    try:
        for future in as_completed(futures,timeout=seconds):
            pid,day=futures[future]
            try:found[day,pid]=future.result()
            except Exception:failed.append((pid,day))
    except TimeoutError:pass
    finally:
        for future,job in futures.items():
            if not future.done():future.cancel();failed.append(job)
        pool.shutdown(wait=False,cancel_futures=True)
    return found,{'requested':len(jobs),'received':len(found),'unresolved':len(jobs)-len(found)}

def _rate(s):
    if not s or not s['known']:return 'Unavailable'
    base=f"{s['hits']}/{s['known']} · {s['rate']:.0f}%"
    if not s['complete']:base+=' · partial'+(f" ({s['missing']} missing)" if s['missing'] else '')
    return base

def _record(s):
    if not s or not s['known']:return 'Unavailable'
    shown=f"{s['hits']}/{s['known']}"
    if not s['complete']:shown+=' · partial'+(f" ({s['missing']} missing)" if s['missing'] else '')
    return shown

def _shown(q):
    f=q['form'];r=q['row'];avg=f['L10']['average']
    return {'Player':q['Player'],'Matchup · CT':q['matchup'],'Over line':q['line'],'Odds':f"{q['odds']:+g}",'Book':q['book'],'L5':f['L5']['rate'],'L10':f['L10']['rate'],'L20':f['L20']['rate'],'Records · L5 / L10 / L20':' / '.join(_record(f[w]) for w in ('L5','L10','L20')),'L10 average':round(avg,2),'BE %':round(q['BE'],1),'L10 − BE (pp)':round(q['L10_minus_BE'],1),'Streak':f['streak'],'Lineup':text(r.get('Lineup_Status')) or 'Not verified'}

def _forge_match(r, market, now):
    """Only evaluate a complete saved 2026-27 pregame record."""
    from math import isfinite
    def val(key):
        try:
            x=float(r.get(key))
            return x if isfinite(x) else None
        except (ValueError,TypeError):
            return None
    assist=market=='Assists'
    day=str(r.get('Date'))[:10]
    if str(r.get('Matrix_'+market))!='Green':return
    start=pd.to_datetime(r.get('StartTimeUTC'),utc=True,errors='coerce')
    checked=pd.to_datetime(r.get('Odds_Checked_UTC'),utc=True,errors='coerce')
    if not checked<=now<start:
        return
    conf=val('Conf_'+market)
    if conf is None or conf<(88 if assist else 77):
        return
    prices=[]
    for s in ('','_1','_2','_3','_4','main'):
        prefix=market if s=='main' else 'BDL_'+market
        line,odds,book=('_Line','_Odds_Over','_Book') if s=='main' else ('_Line'+s,'_Odds'+s,'_Book'+s)
        price=val(prefix+odds)
        if val(prefix+line)==.5 and price is not None and abs(price)>=100:
            prices.append((price,str(r.get(prefix+book,''))))
    if not prices:return
    try:
        log=json.loads(r.get('Form_Log'))
        if log['season']!='2026-27':return
        games=sorted(log['games'],key=lambda g:g['d'],reverse=True)
        if len(games)<5 or len(set(g['d'] for g in games))!=len(games):return
        if any(not '2026-09-01'<=g['d']<day for g in games):return
        if any(type(g[k]) is not int or g[k]<0 for g in games for k in ('g','a')):return
        pts=[g['g']+g['a'] for g in games]
    except (ValueError,KeyError,TypeError,OverflowError,AttributeError):
        return
    if assist:
        x=val('PP_OnIce_xG_L5_per_game')
        if x is None or x<.41 or val('PP_OnIce_xG_L5_Games')!=5:return
        if str(r.get('PP_OnIce_xG_L5_Status'))!='Ready' or str(r.get('PP_OnIce_xG_Recent_AsOf'))[:10]!=day:return
        if not games[0]['d']<=str(r.get('PP_OnIce_xG_Recent_SourceDate'))[:10]<day:return
        if val('Model_Player_GP')!=len(pts):return
        multi=sum(p>=2 for p in pts)
        if 100*multi>38*len(pts):return
        reason=f'{multi}/{len(pts)} multi-point games · L5 PP xGF/g {x:.3f}'
    else:
        x=val('PP_OnIce_xG_per_game')
        if x is None or x<.58 or sum(pts[:5])>5:return
        reason=f'{sum(pts[:5])/5:.2f} points/g L5 · season PP xGF/g {x:.3f}'
    price,book=max(prices,key=lambda item:item[0])
    be=100/(1+(price/100 if price>0 else -100/price))
    return {'Player':str(r.get('Player','')),'Over 0.5':market,'Game':str(r.get('Game','')),
            'Odds':f'{price:+.0f}','Book':book if book not in ('nan','None','') else '—',
            'BE':f'{be:.1f}%','Confidence':int(conf),'Match':reason}


def _forge_panel(frame):
    now=pd.Timestamp.now(tz='UTC')
    today=now.tz_convert('America/Chicago').date().isoformat()
    if not '2026-10-01'<=today<'2027-05-01':return
    picks=[]
    for r in frame.to_dict('records'):
        if str(r.get('Date'))[:10]!=today:continue
        for market in ('Assists','Points'):
            row=_forge_match(r,market,now)
            if row:picks.append(row)
    st.subheader(f'⚒ Forge · {len(picks)} pregame matches')
    st.caption('New profiles · saved over 0.5 prices · historical research only · forward results pending. A player can also appear on an existing card.')
    if picks:
        st.dataframe(pd.DataFrame(picks),hide_index=True,width='stretch')
    with st.expander('How these matches qualify'):
        st.write('Assists · Green 88+ · multi-point games ≤38% this season · L5 on-ice power-play xGF/game ≥0.41')
        st.write('Points · Green 77+ · L5 points/game ≤1.00 · season on-ice power-play xGF/game ≥0.58')
        st.caption('Uses saved pregame logs and prices. Missing required values skip a match. The table is separate from Champion rankings and the graded move records.')


def render_banner(frame):
    if frame.empty:return
    _forge_panel(frame)
    result=scan(frame.to_dict('records'));c=result['coverage']
    st.info(f"🔥 Hot Players · {len(result['hot'])} priced props hit at least7/10 in saved history. Open Hot Players in the sidebar—confidence and matrix do not filter that page.")
    if c['unresolved_props']:st.caption(f"Saved-history coverage: {c['complete_L10_props']}/{c['priced_props']} priced props have a complete L10. Hot Players checks missing histories separately.")

def render(frame,allow_official=False):
    st.subheader('🔥 Hot Players')
    st.caption('Every priced player · no confidence, matrix, move or star-status requirement. At least10 completed games are required for the L10 list.')
    records=frame.to_dict('records');today=datetime.now(ZoneInfo('America/Chicago')).date().isoformat()
    current=[r for r in records if str(r.get('Date',''))[:10]==today]
    overrides={};fetch_status={}
    if allow_official and current:
        with st.spinner('Checking missing player histories…'):
            overrides,fetch_status=supplement(current)
    minimum=st.selectbox('Minimum L10 hit rate',[70,80,90,100],format_func=lambda x:f'{x}% · {x//10}/10+',key='hot_minimum')
    shot_mode=st.selectbox('Shot lines',['2.5 & 3.5','2.5 only','3.5 only','All posted lines (includes alternates)'],key='hot_shot_lines_v1',help='Default: Over 2.5 and 3.5 shots. Alternate lines such as 1.5 are shown only when you select all posted lines. Hit rates and prices always use the exact displayed line.')
    shot_lines={'2.5 & 3.5':(2.5,3.5),'2.5 only':(2.5,),'3.5 only':(3.5,),'All posted lines (includes alternates)':None}[shot_mode]
    st.caption('Shots default to Over 2.5 / 3.5. Alternate lines are opt-in; no lower-line fallback is used.')
    result=scan(records,minimum,overrides,shot_lines=shot_lines);c=result['coverage']
    st.write(f"**{len(result['hot'])} hot priced props** · {c['priced_players']} priced players scanned · {c['complete_L10_props']}/{c['priced_props']} prop histories complete")
    if fetch_status.get('requested'):st.caption(f"Official NHL supplement: {fetch_status['received']}/{fetch_status['requested']} requested histories returned. Used on this page only; model inputs and moves are unchanged.")
    st.caption('Click L5 %, L10 % or L20 % to sort by hit percentage; click again to reverse. Exact counts and partial-window labels are in Records. L5/L10/L20 count this player’s results against the exact posted Over line. L10 − BE compares observed frequency with the saved price; it is not a forecast. Quotes are from the slate’s displayed odds-check time.')
    if c['unresolved_props']:st.warning(f"{c['unresolved_props']} priced props have missing or fewer than10 usable prior games. They are listed below, not silently treated as cold.")
    tabs=st.tabs([f"{LABELS[m]} · {sum(q['market']==m for q in result['hot'])}" for m in MARKETS])
    columns={'Matchup · CT':st.column_config.TextColumn('Matchup · CT',help='Opponent and scheduled start in Central time.'),'L5':st.column_config.NumberColumn('L5 %',format='%.1f%%',help='Observed hit percentage over up to5 prior games. Click to sort numerically. Exact counts and partial-window labels are in Records.'),'L10':st.column_config.NumberColumn('L10 %',format='%.1f%%',help='Hits in exactly10 completed prior games. Click to sort numerically; exact counts are in Records. Missing stats never count as misses or shrink the qualifying denominator.'),'L20':st.column_config.NumberColumn('L20 %',format='%.1f%%',help='Observed hit percentage over up to20 prior games. Click to sort numerically, not by the record text. Short or incomplete histories are marked partial in Records.'),'Records · L5 / L10 / L20':st.column_config.TextColumn('Records · L5 / L10 / L20',help='Exact hits/known games in L5, L10 and L20 order. Partial and missing-stat windows remain explicitly labeled; a shorter history is not a complete L20.'),'L10 average':st.column_config.NumberColumn('L10 average',format='%.2f',help='This player’s stat per game over the same10 games.'),'BE %':st.column_config.NumberColumn('BE %',format='%.1f',help='Break-even percentage of the saved posted odds.'),'L10 − BE (pp)':st.column_config.NumberColumn('L10 − BE (pp)',format='%+.1f',help='Observed L10 hit percentage minus price break-even; not an estimated betting edge.')}
    for tab,market in zip(tabs,MARKETS):
        with tab:
            rows=[_shown(q) for q in result['hot'] if q['market']==market]
            if rows:st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch',column_config=columns)
            else:st.info(f'No complete L10 priced {LABELS[market].lower()} props meet this threshold in the current filters.')
    if result['hot']:
        options=list(range(len(result['hot'])))
        index=st.selectbox('Inspect hot player / prop',options,format_func=lambda i:f"{result['hot'][i]['Player']} · Over {result['hot'][i]['line']:g} {LABELS[result['hot'][i]['market']]}",key='hot_inspect')
        q=result['hot'][index];r=q['row'];gs=overrides.get((q['Date'],q['Player_ID']),display_form_log(r))
        from hot_players import games
        source=games(gs,q['Date']) or []
        st.write('**'+q['Player']+'** · '+q['matchup'])
        role=number(r.get('PP_Role'));role='Saved PP1 tag' if role==2 else 'Saved PP2 tag' if role==1 else 'PP role unavailable'
        pp=number(r.get('PP_TOI_per_game'));toi=number(r.get('TOI_per_game'))
        st.caption(role+(f' · PP {pp:.2f} min/game' if pp is not None else '')+(f' · Total {toi:.1f} min/game' if toi is not None else '')+' · '+q['history_source'])
        goalie=text(r.get('Opp_Goalie'));gaa=number(r.get('Opp_GAA'));sv=number(r.get('Opp_SV'));gp=number(r.get('Opp_GP'))
        st.caption('Opponent goalie: '+(goalie or 'Unavailable')+' · '+(text(r.get('Opp_Goalie_Status')) or 'Status unavailable')+(f' · GAA {gaa:.2f}' if gaa is not None else '')+(f' · SV {sv:.3f}' if sv is not None else '')+(f' · GP {gp:g}' if gp is not None else ''))
        try:
            from pp_pk_windows import columns as pk_columns
            pk=pk_columns(r);parts=[f"{w} {pk['Opp PK '+w+' %']:.1f}%" for w in ('L5','L10','season') if pk.get('Opp PK '+w+' %') is not None]
            if parts:st.caption('Opponent PK: '+' · '.join(parts))
        except (ImportError,KeyError,TypeError):pass
        rows=[]
        for g in source[:20]:
            val=g['g']+g['a'] if q['market']=='Points' and g['g'] is not None and g['a'] is not None else None if q['market']=='Points' else g[{'Goal':'g','Assists':'a','PPP':'pp','SOG':'s'}[q['market']]]
            rows.append({'Date':g['d'],'Stat':val,'Over line':q['line'],'Result':'Unavailable' if val is None else 'Hit' if val>q['line'] else 'Miss','TOI':g['toi']})
        st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
    if result['pending']:
        with st.expander('Missing or short histories · '+str(len(result['pending']))+' priced props'):
            st.dataframe(pd.DataFrame([{'Player':q['Player'],'Prop':LABELS[q['market']],'Over line':q['line'],'Reason':q['reason']} for q in result['pending']]),hide_index=True,width='stretch')
    return result
