"""Standalone HTML downloads for the SSQ pregame record. No network requests."""
from datetime import date, datetime
from html import escape
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

_CT = ZoneInfo("America/Chicago")
_LABEL = {"Goal": "goals", "Points": "points", "Assists": "assists", "PPP": "PPP", "SOG": "SOG"}
_STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#edf1f3;color:#112c3b;font:16px/1.45 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1120px;margin:auto;padding:24px}
header,article,.group{padding:22px 26px;background:white;border-radius:16px;margin-bottom:16px}
header{background:#112c3b;color:white;border-top:5px solid #35dbbb}
h1,h2,h3,p{margin:0}h1{font-size:2.1rem;line-height:1.15;margin:6px 0}
h2{font-size:1.28rem;line-height:1.3}h3{font-size:1rem;margin-top:14px}
p{margin-top:6px}.note,small{color:#4c6573;font-size:.87rem}small{display:block}
.kicker{display:block;letter-spacing:.12em;font-size:.76rem;font-weight:800;text-transform:uppercase;color:#007461}
header .kicker{color:#7af6d6}header p{color:#e3edf5;font-size:.91rem}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-top:14px}
.slip{padding:14px;background:#f3f7fa;border-top:3px solid #d09539;overflow-wrap:anywhere}
.slip h3{margin:0 0 8px}.slip .kicker{color:#81500a}
ol{margin:0;padding-left:1.3em;font-size:.92rem}li{margin-bottom:6px}
a{color:#00665e;text-underline-offset:3px}.scroll{overflow:auto;margin-top:10px}
table{border-collapse:collapse;width:100%;font-size:.94rem}
th,td{padding:8px 10px;text-align:right;vertical-align:top;white-space:nowrap}
th{background:#e9f0f4;font-size:.83rem}th:first-child,td:first-child{text-align:left;white-space:normal;min-width:7em}
tbody tr+tr{border-top:1px solid #dae3e8}.money{color:#006453;font-weight:750}
article{border-top:4px solid #168579}article h2{margin-top:5px}
.pair{display:grid;grid-template-columns:1fr 1.3fr;gap:22px}.pair>*{min-width:0}
.story p{max-width:78ch}.story .intro{font-size:1.1em;max-width:80ch}
.sources{padding-top:12px;border-top:1px solid #dae3e8;margin-top:18px}
@media(max-width:900px){.pair,.grid{grid-template-columns:1fr}.pair{gap:0}}
@media screen and (max-width:720px){
main{padding:9px}header,article,.group{padding:16px 13px;margin-bottom:9px;border-radius:11px}
h1{font-size:1.65rem}.list table,.list tbody,.list tr{display:block}
.list thead{position:absolute;clip-path:inset(100%);height:1px;width:1px;overflow:hidden}
.list tr{display:flex;flex-wrap:wrap;padding:10px 0;gap:4px 13px}
.list td{padding:0;white-space:normal;display:flex;gap:5px;font-size:.9rem;text-align:left;flex-wrap:wrap}
.list td:first-child{width:100%;font-size:1rem}
.list td:not(:first-child)::before{content:attr(data-label);font-size:.82rem;color:#4c6573}
.story th,.story td{padding:5px;font-size:.82rem}
}
@page{size:auto;margin:12mm}
@media print{
body{background:white;font-size:9pt;color:#112c3b}main{padding:0;max-width:none}
header,article,.group{padding:5pt 0;border-radius:0;margin-bottom:5pt;background:white}
header,header p,header .kicker{color:#112c3b}h1{font-size:18pt;margin:3pt 0}
h2{font-size:12pt}h3{font-size:10pt;margin-top:6pt}p{margin-top:3pt}
small,.note,header p,.kicker{font-size:8pt}.scroll{overflow:visible;margin-top:5pt}
table,th,td,ol{font-size:8.5pt}th,td{padding:3pt 4pt;white-space:normal}
.grid{grid-template-columns:repeat(3,minmax(0,1fr));gap:8pt;margin-top:7pt}
.slip{padding:5pt}.slip h3{font-size:9pt;margin-bottom:4pt}li{margin-bottom:3pt}
.pair{grid-template-columns:1fr 1.3fr;gap:10pt}article{break-before:page}
h2,h3{break-after:avoid}tr,.slip,.scroll,.sources{break-inside:avoid}
}
"""


def _h(value):
    return escape(str(value), quote=True)


def _link(title, url):
    text = _h(title)
    try:
        parts = urlparse(str(url))
        if parts.scheme == "https" and parts.hostname and not parts.username:
            return f'<a href="{_h(url)}" rel="noreferrer">{text}</a>'
    except ValueError:
        pass
    return text


def _time(value):
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("Missing time zone")
    return dt.astimezone(_CT).strftime("%I:%M %p CT").lstrip("0")


def _pick(leg):
    return f'{leg["player"]} · Over {float(leg["line"]):g} {_LABEL[leg["market"]]}'


def _price(t):
    return _link(f'{t["odds"]:+d}', t["source"])


def _be(t):
    odds = t["odds"]
    return f'{100 / (1 + (odds / 100 if odds > 0 else 100 / -odds)):.1f}%'


def _table(headers, rows, *, prepared=False):
    """The prepared flag is for already escaped cells built by _selection only."""
    head = "".join(f'<th scope="col">{_h(s)}</th>' for s in headers)
    body = []
    for values in rows:
        if len(headers) != len(values):
            raise ValueError("Bad SSQ table width")
        cells = "".join(f'<td data-label="{_h(label)}">{v if prepared else _h(v)}</td>'
                        for label, v in zip(headers, values))
        body.append(f"<tr>{cells}</tr>")
    return (f'<div class="scroll"><table><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def _selection(t, top=False):
    legs = t["legs"]
    desc = "<br>".join(f'<strong>{_h(_pick(leg))}</strong>' for leg in legs)
    games = dict.fromkeys((leg["game"], leg["start_utc"]) for leg in legs)
    times = "<br>".join(f'{_h(g)} · {_time(start)}' for g, start in games)
    common = [desc, times, _h(t["book"]), _price(t), _be(t)]
    if top:
        return common + [f"{int(n)}/{w}" for n, w in zip(t["hits"], (5, 10, 20))]
    return common + [_h(t["category"])]


def _combo(combo, refs):
    legs = [refs[key] for key in combo["refs"]]
    if len(legs) != 3 or len({t["book"] for t in legs}) != 1:
        raise ValueError("Expected three legs from one book")
    items = []
    for t in legs:
        leg, = t["legs"]
        items.append(f'<li>{_h(_pick(leg))}<small>{_h(leg["game"])} · {_price(t)}</small></li>')
    return (f'<section class="slip"><span class="kicker">{_h(combo["kind"])} · {_h(legs[0]["book"])}</span>'
            f'<h3>{_h(combo["title"])}</h3><ol>{"".join(items)}</ol>'
            f'<p class="note">{_h(combo["note"])}</p></section>')


def _story(s, t):
    leg, = t["legs"]
    if (s["price"] != t["odds"] or s["book"] != t["book"] or
            any(s[k] != leg[k] for k in ("player", "player_id", "game", "game_id", "market", "line"))):
        raise ValueError("Analysis does not match the frozen ticket")
    form = _table(["Window", "Hits", "Rate", "Average"], s["forms"])
    trend = _table(["Metric", "Prior 10", "Last 10"], s["trend"])
    matchup = _table(["Team rate", "Season", "L20", "Prior 10", "L10", "L5"], s["matchup"])
    sections = "".join(f"<h3>{_h(title)}</h3><p>{_h(detail)}</p>" for title, detail in s["sections"])
    links = " · ".join(_link(k, v) for k, v in s["sources"])
    profile = (_table(["Period", "W/N", "Hit", "Avg. BE", "Players", "Games", "Units", "ROI"],
                      s["profile"]) if s.get("profile") else "")
    log = _table(s["columns"], s["trail"]) if s.get("columns") and s.get("trail") else ""
    if s.get("log"):
        log = "<h3>Last 20 appearances</h3>" + _table(
            ["Game date", "Opponent", _LABEL[leg["market"]].capitalize() if leg["market"] not in ("SOG", "PPP")
             else leg["market"], "TOI"], s["log"])
    return f"""<article class="story">
<span class="kicker">{_h(s['tag'])} · {_h(leg['game'])} · {_time(leg['start_utc'])}</span>
<h2>{_h(_pick(leg))} &nbsp; {_price(t)} · {_h(t['book'])} · BE {_be(t)}</h2>
<p class="intro">{_h(s['intro'])}</p>
<div class="pair"><section><h3>Form at this line</h3>{form}</section>
<section><h3>Two separate ten-game stretches</h3>{trend}</section></div>
<h3>Both sides of the matchup per 60 minutes</h3>{matchup}
<p class="note">On-ice xGF measures team chances with the player on the ice.
Team PP and PK rates use 5v4 and 4v5 respectively.</p>
{sections}
<h3>Price and break-even</h3><p>{_h(s['price_text'])}</p><p class="note">{_h(s['marketnote'])}</p>
<h3>Scope of the evidence</h3><p>{_h(s['test'])}</p>{profile}{log}
<p class="sources note">{links}</p></article>"""


def render(lock, report, analysis, expanded=False):
    """Render checked SSQ documents without changing the underlying records."""
    day = lock["date"]
    if report["date"] != day:
        raise ValueError("Mixed slate dates")
    label = date.fromisoformat(day).strftime("%A, %B %d, %Y")
    title = "Pregame report" if not expanded else "Pregame analysis"
    refs = {t["id"]: t for t in report["tickets"]}
    heads = ["Pick", "Matchup & start", "Book", "Price", "BE"]
    tracked = _table(heads + ["Type"], [_selection(t) for t in lock["tickets"]], prepared=True)
    count = len(lock["tickets"])
    pieces = [f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SSQ 2.0 Picks · {_h(label)} · {title}</title><style>{_STYLE}</style></head>
<body><main><header><span class="kicker">SSQ 2.0 Picks · NHL · {title}</span>
<h1>{_h(label)}</h1><p>Picks locked {_time(lock['locked_utc'])} · Report locked {_time(report['locked_utc'])}</p>
</header><section class="group list"><h2>Priced paper picks</h2>
<p class="note">{count} {"ticket" if count == 1 else "tickets"} · 1 unit each. Only these tickets count toward net units and ROI.
BE is the break-even hit rate at the saved price.</p>{tracked}</section>"""]
    if report["top"]:
        props = _table(heads + ["L5", "L10", "L20"],
                       [_selection(refs[k], True) for k in report["top"]], prepared=True)
        pieces.append(f"""<section class="group list"><h2>Top pick for each prop</h2>
<p class="note">Reference only. Counts show hits over the last 5, 10 and 20 games before puck drop.
Repeated picks add no stake.</p>{props}</section>""")
    if report["combos"]:
        slips = "".join(_combo(c, refs) for c in report["combos"])
        pieces.append(f"""<section class="group"><h2>Three-leg combinations</h2>
<p class="note">Tracked separately by outcome. Prices are for individual legs. No combined price or units are recorded.
Overlapping tickets share risk.</p><div class="grid">{slips}</div></section>""")
    if expanded:
        if analysis["date"] != day or analysis["locked_utc"] != lock["locked_utc"]:
            raise ValueError("Analysis from another card")
        stories = {s["id"]: s for s in analysis["stories"]}
        if len(stories) != len(analysis["stories"]) or stories.keys() != {t["id"] for t in lock["tickets"]}:
            raise ValueError("Analysis ticket mismatch")
        pieces.extend(_story(stories[t["id"]], t) for t in lock["tickets"])
    return "".join(pieces) + "</main></body></html>\n"
