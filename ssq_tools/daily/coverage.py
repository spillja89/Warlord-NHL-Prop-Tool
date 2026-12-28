"""One SSQ morning snapshot. No scheduler, grading, bets or publication."""
import argparse, json, re, unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import requests
from bs4 import BeautifulSoup

ET = ZoneInfo("America/New_York")
CT = ZoneInfo("America/Chicago")
NHL = "https://api-web.nhle.com/v1/"
BS = "https://betsharp.com/nhl/"
OPT = "https://www.optimal-bet.com"
MARKETS = {
    "Points": ("hockey_points","Points","points","Points"),
    "Assists": ("hockey_assists","Assists","assists","Assists"),
    "Goal": ("anytime_goal","Anytime Goal Scorer","goals","Anytime Goalscorer"),
    "SOG": ("shots","Shots on Goal","shotsTotal","Shots"),
    "PPP": ("pp_points","Power Play Points","powerPlayPoints","Power Play Points"),
}
BOOKS = {"DraftKings","FanDuel","BetMGM","BetRivers","Caesars","bet365","Fanatics"}
ALIASES = dict(SJ="SJS",TB="TBL",LA="LAK",NJ="NJD",WAS="WSH",MON="MTL",VEG="VGK",UTAH="UTA")
def now():
    return datetime.now(timezone.utc).replace(microsecond=0)

def norm(name):
    return re.sub('[^a-z0-9]', '', unicodedata.normalize('NFKD',name).encode('ascii','ignore').decode().lower())

def require(ok, why):
    if not ok:
        raise ValueError(why)

def eligible(g, at):
    return g["gameState"] in ("FUT","PRE") and g["gameScheduleState"]=="OK" and at < datetime.fromisoformat(g["startTimeUTC"])

def read(url):
    r = requests.get(url,timeout=12)
    r.raise_for_status()
    require(r.url.split('?')[0].rstrip('/') == url.split('?')[0].rstrip('/'),"redirect")
    at = now()
    if url.startswith(NHL):
        return r.json()
    require(abs((parsedate_to_datetime(r.headers["Date"])-at).total_seconds()) < 300
            and int(r.headers.get("Age",0)) < 300,"stale response")
    return BeautifulSoup(r.content,"html.parser"),at

def cells(table,row,goal):
    books = [x.get("title") for x in table.select('thead th .booklogo')]
    values = [x.get_text(' ',strip=True) for x in row.select("td,th")]
    headers=table.select("thead th")
    require(books and len(set(books))==len(books) and len(values)==len(headers)
            and all(x.select_one('.booklogo') for x in headers[-len(books):]),"book layout")
    for book,v in zip(books,values[-len(books):]):
        if book not in BOOKS:
            continue
        hit = re.fullmatch(r'([+-]\d+)',v) if goal else re.fullmatch(r'(\d+\.5) o ([+-]\d+)(?: u [+-]\d+)?',v)
        if hit:
            yield book, .5 if goal else float(hit[1]), int(hit[1 if goal else 2]),v

def bulk(soup,market,g,team,name,index=None):
    table=soup.table
    require(table is not None,"no table")
    start=datetime.fromisoformat(g['startTimeUTC']).astimezone(ET)
    code=MARKETS[market][0]
    for row in (index.get(norm(name),[]) if index is not None else table.select('tr[data-name]')):
        tag=row.select_one(".tm")
        if not tag or ALIASES.get(tag.text.strip(),tag.text.strip())!=team:
            continue
        if norm(row.select_one('a').get_text(strip=True))!=norm(name):
            continue
        link=row.select_one('a.hist-ico')
        if not link or not link['href'].startswith('/nhl/game/'+g['gameDate']+'-') or '/history?m='+code+'&' not in link['href']:
            continue
        event=row.select('td')[1].get_text(' ',strip=True).split()
        if len(event)!=5 or event[1]!='@' or [ALIASES.get(t,t) for t in event[:3:2]]!=[g[k]['abbrev'] for k in ('awayTeam','homeTeam')]:
            continue
        if event[3:] != [start.strftime('%a'),start.strftime('%I:%M%p').lstrip('0')]:
            continue
        yield from cells(table,row,market=='Goal')

def player_page(soup,g,name):
    require(norm(soup.h1.get_text(strip=True))==norm(name),"name mismatch")
    start=datetime.fromisoformat(g['startTimeUTC']).astimezone(ET)
    teams=' @ '.join(g[k]['commonName']['default'] for k in ('awayTeam','homeTeam'))
    event=soup.get_text(' ',strip=True).partition('Next game:')[2].partition(' ET')[0].strip().replace(' ,',',')
    require(event==teams+start.strftime(', %a, %b %d, %I:%M %p').replace(' 0',' '),"wrong fixture")
    for row in soup.table.select('tr')[1:]:
        for market,(_,label,_,_) in MARKETS.items():
            if row.find('td') and row.find('td').get_text(' ',strip=True)==label:
                for cell in cells(soup.table,row,market=='Goal'):
                    yield market,cell

def directory(soup):
    out=defaultdict(set)
    for a in soup.select('a[href^="/nhl/players/"]'):
        if re.fullmatch('/nhl/players/[0-9a-f-]{36}/[a-z0-9-]+',a['href']):
            out[norm(a.get_text(' ',strip=True))].add(a['href'])
    return {k:next(iter(v)) for k,v in out.items() if len(v)==1}

def optimal(soup,at,g,team,name,market):
    title=MARKETS[market][3]
    require(norm(soup.h1.get_text(' ',strip=True))==norm(name+title),"player or market mismatch")
    t=soup.get_text(' ',strip=True)
    day=datetime.fromisoformat(g['startTimeUTC']).astimezone(ET).strftime('%b %d').replace(' 0',' ')
    require('Next Game '+day+' Props' in t and re.search(re.escape(title)+r' '+team+r' ',t,re.I),"team or date mismatch")
    clock=re.search('Odds updated '+day+r', (\d+:\d+ [AP]M) ET',t)
    require(clock,"missing update")
    stamp=datetime.strptime(g['gameDate']+' '+clock[1],'%Y-%m-%d %I:%M %p').replace(tzinfo=ET)
    require(-60<=(at-stamp).total_seconds()<=540,"stale quote")
    root=soup.select_one('#player-root')
    require(root and root.get('data-team','').upper()==team and root.get('data-league')=='NHL'
            and norm(root.get('data-full-name',''))==norm(name),"wrong player metadata")
    for card in root.select('.prop-card'):
        if card.get('data-ppt')!=MARKETS[market][2]:
            continue
        body=card.get_text(' ',strip=True)
        line_match=re.match(re.escape(title)+r' O/U (\d+\.5) ',body)
        if not line_match:
            continue
        line=line_match[1]
        # Alternate lines often have no fair-odds heading. Require the exact
        # over label on that card and never mix rows across cards or sides.
        sections=card.select('.pc-odds')
        if len(sections)!=1 or 'Hit rate vs Over '+line+' ' not in body:
            continue
        head=sections[0].select_one('.pc-sec-head').get_text(' ',strip=True)
        if head!='Odds analysis' and not head.startswith('Odds analysis Over '+line+' '):
            continue
        for row in sections[0].select('li.oa-row'):
            label=row.select_one('.oa-name').get_text(strip=True)
            price=row.select_one('.oa-odds').get_text(strip=True)
            book=next((v for v in BOOKS if v.lower()==label.lower()),None)
            if book and re.fullmatch(r'[+-]\d+',price):
                yield book,float(line),int(price),label+' '+price

def scores(soup,g,name):
    start=datetime.fromisoformat(g['startTimeUTC']).astimezone(ET)
    teams=[k['abbrev'] for k in (g['awayTeam'],g['homeTeam'])]
    event=soup.get_text(' ',strip=True).partition('Latest Props ')[2].partition(' ET')[0].split()
    require(len(event)==6 and event[1]=='@' and [ALIASES.get(x,x) for x in event[:3:2]]==teams
            and event[3:]==[start.strftime('%a'),start.strftime('%m/%d'),start.strftime('%I:%M%p').lower().lstrip('0')],"wrong fixture")
    table=soup.select_one('table.odds-table')
    books=[x['alt'].lower() for x in table.select('thead th.book-logo img[alt]')]
    labels={'goals':'Goal','assists':'Assists','points':'Points','shots-on-goal':'SOG','power-play-points':'PPP'}
    for body in table.select('tbody[data-key]'):
        market=labels.get(body['data-key'].split('--')[-1].split('-p-')[0])
        if not market:
            continue
        td=body.tr.select('td,th')
        require(len(td)==len(books)+1 and norm(td[0].get_text(strip=True))==norm(name),"scores identity or layout")
        for tag,cell in zip(books,td[1:]):
            book=next((v for v in BOOKS if v.lower()==tag),None)
            proof=cell.get_text(' ',strip=True)
            hit=re.match(r'^o(\d+\.5) ([+-]\d+|even)(?: |$)',proof)
            if book and hit and (market!='Goal' or hit[1]=='0.5'):
                yield market,(book,float(hit[1]),100 if hit[2]=='even' else int(hit[2]),proof)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--player',action='append',default=[],help='TEAM:NHL_ID for targeted backups')
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    day=now().astimezone(CT).date().isoformat()
    week=read(NHL+'schedule/'+day)['gameWeek']
    games=next(d['games'] for d in week if d['date']==day)
    for g in games:
        g['gameDate']=day
    rows=[]; errors=[]; sources={}; roster={}; bygame={}
    def attempt(label,fn):
        try:
            return fn()
        except Exception as e:
            errors.append([label,str(e)[:170]])
    def many(urls):
        with ThreadPoolExecutor(4) as pool:
            sources.update(zip(urls,pool.map(lambda u:attempt(u,lambda:read(u)),urls)))
    live=[g for g in games if eligible(g,now())]
    teams={g[k]['abbrev']:g for g in live for k in ('awayTeam','homeTeam')}
    require(len(teams)==2*len(live),"ambiguous schedule")
    urls={t:NHL+'roster/'+t+'/'+str(g['season']) for t,g in teams.items()}
    markets={m:BS+'props?m='+v[0] for m,v in MARKETS.items()}
    sa='https://www.scoresandodds.com'
    if live:
        many([*urls.values(),*markets.values(),OPT+'/nhl/players',sa+'/nhl/props'])
    for team,u in urls.items():
        data=sources[u] or {}
        for x in data.get('forwards',[])+data.get('defensemen',[]):
            roster[team,x['id']]=x['firstName']['default']+' '+x['lastName']['default']
    names=[norm(n) for n in roster.values()]
    roster={k:n for k,n in roster.items() if names.count(norm(n))==1}
    def add(t,i,m,u,vals):
        g=teams[t]; at=sources[u][1]
        require(eligible(g,at) and names.count(norm(roster[t,i]))==1,"ambiguous or closed")
        for book,line,price,proof in vals:
            if book in BOOKS and 100<=abs(price)<=100000 and line in {'Points':(.5,1.5),'Assists':(.5,1.5),'Goal':(.5,),'PPP':(.5,),'SOG':(1.5,2.5,3.5,4.5)}[m]:
                rows.append(dict(id=i,name=roster[t,i],team=t,game_id=g['id'],game=g['awayTeam']['abbrev']+'@'+g['homeTeam']['abbrev'],start_utc=g['startTimeUTC'],market=m,book=book,line=line,price=price,observed=at.isoformat(),url=u,proof=proof))
    for m,u in markets.items():
        if sources.get(u):
            index=defaultdict(list)
            for tr in sources[u][0].select('table tr[data-name]'):
                if tr.select_one('.tm') and tr.select_one('a'):
                    index[norm(tr.select_one('a').get_text(strip=True))].append(tr)
            for (t,i),n in roster.items():
                attempt(u,lambda:add(t,i,m,u,bulk(sources[u][0],m,teams[t],t,n,index)))
    targets=set()
    for item in args.player:
        t,i=item.split(':'); i=int(i)
        if (t,i) in roster:
            targets.add((t,i))
        else:
            errors.append([item,'closed game or missing official roster ID'])
    page=sources.get(sa+'/nhl/props')
    links_by_name=defaultdict(set)
    if page:
        for a in page[0].select('.props-name a[href]'):
            if re.fullmatch('/prop-bets/[0-9]+/[a-z0-9-]+',a['href']):
                links_by_name[norm(a.get_text(strip=True))].add(sa+a['href'])
    priority={key:i for i,key in enumerate(links_by_name)}
    # Prefer players appearing on the current scoring board.
    def missing(g,m,pid=None):
        lines={r['line'] for r in rows if r['game_id']==g['id'] and r['market']==m and (pid is None or r['id']==pid)}
        return not ({'Points':{.5,1.5},'SOG':{2.5}}.get(m,{.5}) <= lines)
    for t,g in teams.items():
        if any(missing(g,m) for m in markets):
            pool=[k for k in roster if k[0]==t]
            pool.sort(key=lambda k:priority.get(norm(roster[k]),9999))
            if not any(k[0]==t for k in targets):
                targets.update(pool[:1])
    directory_page=sources.get(OPT+'/nhl/players')
    ids=directory(directory_page[0]) if directory_page else {}
    def slug(n):
        return '-'.join(norm(x) for x in n.split())
    player_urls={k:BS+'player/'+slug(roster[k]) for k in targets
                 if any(not any(r['id']==k[1] and r['market']==m for r in rows) for m in markets)}
    many(list(dict.fromkeys(player_urls.values())))
    for (t,i),u in player_urls.items():
        def parse():
            for m,cell in player_page(sources[u][0],teams[t],roster[t,i]):
                add(t,i,m,u,[cell])
        if sources[u]:
            attempt(u,parse)
    secondary={k:next(iter(links_by_name[norm(roster[k])])) for k in targets
               if len(links_by_name[norm(roster[k])])==1 and
               any(not any(r['id']==k[1] and r['market']==m for r in rows) for m in markets if m!='PPP')}
    many(list(dict.fromkeys(secondary.values())))
    for (t,i),u in secondary.items():
        def parse_scores():
            for m,cell in scores(sources[u][0],teams[t],roster[t,i]):
                add(t,i,m,u,[cell])
        if sources[u]:
            attempt(u,parse_scores)
    links={}
    for t,i in sorted(targets):
        key=norm(roster[t,i])
        need=[(m,v) for m,v in MARKETS.items() if missing(teams[t],m,i if f'{t}:{i}' in args.player else None)]
        if not need:
            continue
        if key not in ids:
            errors.append([roster[t,i],"missing or ambiguous current OPTIMAL listing"])
            continue
        for m,v in need:
            if len(links)<12:
                links[t,i,m]=OPT+ids[key]+'/'+v[2]
    for t,i,m in sorted(links,key=lambda x:f'{x[0]}:{x[1]}' not in args.player):
        u=links[t,i,m]
        if f'{t}:{i}' not in args.player and not missing(teams[t],m):
            continue
        sources[u]=attempt(u,lambda:read(u))
        if not sources[u] and '429' in errors[-1][1]:
            break
        if sources.get(u):
            attempt(u,lambda:add(t,i,m,u,optimal(*sources[u],teams[t],t,roster[t,i],m)))
    end=now()
    rows=[r for r in rows if end<datetime.fromisoformat(r['start_utc']) and (end-datetime.fromisoformat(r['observed'])).total_seconds()<540]
    for g in games:
        group=[r for r in rows if r['game_id']==g['id']]
        counts={m:len({r['id'] for r in group if r['market']==m}) for m in MARKETS}
        counts['Points 0.5']=len({r['id'] for r in group if r['market']=='Points' and r['line']==.5})
        counts['Points 1.5']=len({r['id'] for r in group if r['market']=='Points' and r['line']==1.5})
        counts['SOG 2.5']=len({r['id'] for r in group if r['market']=='SOG' and r['line']==2.5})
        bygame[g['id']]=dict(game=g['awayTeam']['abbrev']+'@'+g['homeTeam']['abbrev'],state='closed' if not eligible(g,end) else 'priced' if group else 'unverified',markets=counts)
    report=dict(date=day,observed=end.isoformat(),games=bygame,offers=rows,errors=errors)
    with args.output.open('x',encoding='utf8') as f:
        json.dump(report,f,ensure_ascii=False,indent=2)
    print(bygame,len(rows),'observations',len(errors),'diagnostics')
    if any(g['state']=='unverified' for g in bygame.values()):
        sys.exit(2)

if __name__=='__main__':
    import sys
    main()
