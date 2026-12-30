"""Read-only rendering of a dated SSQ ranking snapshot. No scoring or ticket writes."""

from datetime import datetime
from html import escape
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

_CT = ZoneInfo("America/Chicago")
_PAGE_SIZE = 8
_SPLITS = ["Season", "L20", "L10", "Prior 5", "L5"]

# The same markup is embedded in both the Streamlit board and the download.
# Scope every style to the snapshot so the archived ticket pages remain intact.
_STYLE = """<style>
.ssq-slate{container-type:inline-size;font:normal 1rem/1.45 system-ui,sans-serif;
 font-variant-numeric:tabular-nums;overflow-wrap:anywhere;min-width:0;margin:0 0 14px;
 --ice:#f4f8fb;--muted:#bfcede;--mint:#79f0c8;--gold:#ffda82;--line:#39536a}
.ssq-slate *{box-sizing:border-box}
.ssq-slate .sq-panel{background:#102235;color:var(--ice);border:1px solid #3b536a;
 border-radius:14px;overflow:hidden;margin:0 0 10px}
.ssq-slate .sq-intro{border-top:4px solid #44dfb4;padding:16px 19px;
 background:linear-gradient(110deg,#102235,#1b3850)}
.ssq-slate .sq-flex{display:flex;align-items:center;justify-content:space-between;
 flex-wrap:wrap;gap:5px 14px}
.ssq-slate .sq-tag{font-size:.76rem;text-transform:uppercase;letter-spacing:.085em;
 color:var(--mint);font-weight:750}
.ssq-slate .sq-name{font-size:1.14rem;font-weight:750;color:var(--ice);line-height:1.25}
.ssq-slate .sq-meta{font-size:.87rem;color:var(--muted)}
.ssq-slate .sq-meta b{color:var(--ice)}
.ssq-slate .sq-gold{color:var(--gold);font-weight:750}
.ssq-slate .sq-sample{display:inline-block;padding:2px 9px;border-radius:12px;
 background:#392f21;border:1px solid #93713a;color:var(--gold);font-size:.8rem;font-weight:700}
.ssq-slate .sq-price{color:var(--mint);font-weight:760;font-size:1.16rem}
.ssq-slate .sq-spacer{margin-top:9px}
.ssq-slate summary{cursor:pointer;list-style:none;padding:14px 18px;color:var(--ice)}
.ssq-slate summary::-webkit-details-marker{display:none}
.ssq-slate summary:focus-visible,.ssq-slate a:focus-visible{outline:2px solid var(--mint);outline-offset:-3px}
.ssq-slate summary:hover{background:#ffffff08}
.ssq-slate .sq-action{font-size:.85rem;font-weight:690;color:var(--mint)}
.ssq-slate .sq-action::before{content:"＋ ";font-weight:700}
.ssq-slate details[open]>summary .sq-action::before{content:"− "}
.ssq-slate .sq-coverage{border-top:1px solid var(--line);margin-top:10px}
.ssq-slate .sq-coverage summary{padding:12px 0 1px}
.ssq-slate .sq-body{border-top:1px solid var(--line);padding:14px 18px}
.ssq-slate .sq-key{margin-top:14px;margin-bottom:6px;color:var(--mint);font-size:.93rem;font-weight:720}
.ssq-slate .sq-scroll{overflow:auto;max-width:100%;margin:6px 0 9px}
.ssq-slate table{border-spacing:0;border-collapse:separate;width:100%;margin:0;font-size:.88rem;color:var(--ice)}
.ssq-slate :is(td,th){padding:7px;text-align:right;white-space:nowrap;border:0;
 border-bottom:1px solid var(--line);font-size:inherit;font-weight:470;vertical-align:middle}
.ssq-slate th{background:#223c51;font-weight:690;color:var(--ice)}
.ssq-slate :is(th,td):first-child{position:sticky;left:0;text-align:left;min-width:7em;
 max-width:14em;white-space:normal;background:#142b40}
.ssq-slate th:first-child{background:#223c51}
.ssq-slate tr:last-child td{border:0}
.ssq-slate a{color:var(--mint);text-decoration:underline;text-underline-offset:3px}
.ssq-slate .sq-links{display:flex;flex-wrap:wrap;gap:6px 14px;
 margin-top:12px;border-top:1px solid var(--line);padding-top:10px;font-size:.85rem}
.ssq-slate .sq-forms{display:flex;gap:4px 15px;flex-wrap:wrap}
@container (max-width:560px){
 .ssq-slate .sq-body,.ssq-slate .sq-intro,.ssq-slate summary{padding:12px}
 .ssq-slate .sq-price{font-size:1.05rem}
 .ssq-slate .sq-forms{gap:4px 9px}
 .ssq-slate table{font-size:.8rem}
 .ssq-slate :is(td,th){padding:6px 5px}
 .ssq-slate :is(th,td):first-child{max-width:8em}
 .ssq-slate .sq-meta{font-size:.82rem}
}
@media print{
 .ssq-slate .sq-panel{break-inside:avoid;border:1px solid #8294a3}
 .ssq-slate,.ssq-slate *{color:#102235!important;background:white!important}
 .ssq-slate .sq-scroll{overflow:visible}
 .ssq-slate :is(td,th){white-space:normal;font-size:8pt;padding:3px}
}
</style>"""


def _h(value):
    return escape(str(value) if value is not None else "—", quote=True)


def _link(label, url):
    text = _h(label)
    try:
        p = urlsplit(str(url))
        if p.scheme == "https" and p.hostname and p.username is None:
            return f'<a href="{_h(url)}" target="_blank" rel="noopener noreferrer">{text}</a>'
    except ValueError:
        pass
    return text


def _time(iso):
    stamp = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("Missing SSQ timestamp zone")
    return stamp.astimezone(_CT).strftime("%I:%M %p CT").lstrip("0")


def _table(label, headers, rows):
    if not rows:
        return '<div class="sq-meta">No verified figures for this comparison.</div>'
    head = "".join(f'<th scope="col">{_h(h)}</th>' for h in headers)
    cells = []
    for row in rows:
        if len(row) != len(headers):
            raise ValueError("Incorrect SSQ slate table width")
        cells.append("<tr>" + "".join(f"<td>{_h(cell)}</td>" for cell in row) + "</tr>")
    return (
        f'<div class="sq-scroll" tabindex="0"><table aria-label="{_h(label)}">'
        f'<thead><tr>{head}</tr></thead><tbody>{"".join(cells)}</tbody></table></div>'
    )


def _intro(slate):
    games, props, rows = slate["games"], slate["props"], slate["rows"]
    covered = sum(g["ranked"] > 0 for g in games)
    coverage = _table(
        "Coverage by game",
        ["Game", "Status", "Ranked", *props],
        [[g["game"], g["state"], g["ranked"], *(g["counts"].get(p) for p in props)] for g in games],
    )
    notes = "".join(
        f'<div class="sq-meta"><b>{_h(g["game"])}</b> · {_h(g["note"])}</div>'
        for g in games
        if g.get("note")
    )
    excluded = " · ".join(f"{_h(reason)} ({_h(n)})" for reason, n in slate.get("excluded", {}).items() if n)
    if excluded:
        notes += f'<div class="sq-meta sq-spacer"><b>Excluded</b> · {excluded}</div>'
    return f"""<div class="sq-panel sq-intro">
<div class="sq-flex"><span class="sq-tag">SSQ 2.0 · Pregame rankings</span>
<span class="sq-meta">{_h(slate["date"])} · {_time(slate["observed"])}</span></div>
<div class="sq-name sq-spacer">{len(rows)} ranked props · {covered} of {len(games)} games represented</div>
<div class="sq-meta sq-spacer">Compare overs at the saved prices. Only locked tickets count toward
results. Scores compare plays on a 100-point scale and do not predict hit probability.</div>
<details class="sq-coverage"><summary><span class="sq-action">How we ranked them and what each game covered</span></summary>
<div class="sq-spacer">{_h(slate["method"])}</div>{coverage}{notes}
<div class="sq-meta sq-spacer">BE means break-even at the listed price. Recent hit rates describe
previous appearances. Plays from the same player or game can overlap.</div></details></div>"""


def _sample_badge(row):
    games = row.get("sample_games")
    if games is None or games >= 20:
        return ""
    return f'<span class="sq-sample">Small sample · {games:d} games</span>'


def _card(r):
    prop, _, line = r["prop"].rpartition(" ")
    label = f"Over {line} {prop}" if prop else f"Over {r['prop']}"
    saved = '<span class="sq-gold">On locked card</span>' if r.get("locked") else ""
    badge = _sample_badge(r)
    rates = {str(window).lower(): (record, pct) for window, record, pct, _ in r["forms"]}
    hits = "".join(
        f"<span>{w} <b>{_h(n)}</b> {_h(pct)}</span>"
        for w in ("L5", "L10", "Season" if badge else "L20")
        for n, pct in [rates.get(w.lower(), ("—", ""))]
    )
    sources = " ".join(_link(title, url) for title, url in r["sources"] if url and url != r["url"])
    form = _table("Hit rate at this line", ["Window", "Hits", "Hit rate", "Average"], r["forms"])
    player_headers = ["Player metric", *_SPLITS]
    player_rows = r["player_rows"]
    if badge:
        # The skater lacks a full L20. Team windows are independent.
        del player_headers[2]
        player_rows = [row[:2] + row[3:] for row in player_rows]
    player = _table("Skater trends", player_headers, player_rows)
    matchup = _table("Team and opponent", ["Team metric", *_SPLITS], r["matchup"])
    parts = " · ".join(
        f"{label} {n:.1f}/{limit}"
        for label, n, limit in zip(
            ("Form", "Price", "Production", "Role", "Matchup"), r.get("parts", []), (30, 25, 20, 10, 15)
        )
    )
    return f"""<details class="sq-panel"><summary>
<div class="sq-flex"><span class="sq-tag">#{r["rank"]:d} overall · #{r["prop_rank"]:d} {_h(r["prop"])}</span>{badge}
<span class="sq-meta">{saved} &nbsp; Score <b>{r["score"]:.1f}</b></span></div>
<div class="sq-flex sq-spacer"><span class="sq-name">{_h(r["player"])} · {_h(label)}</span>
<span><span class="sq-price">{r["price"]:+d}</span> · {_h(r["book"])} · BE {r["be"]:.1f}%</span></div>
<div class="sq-flex sq-spacer"><span class="sq-meta">{_h(r["team"])} · {_h(r["game"])} · {_time(r["start_utc"])}</span>
<span class="sq-forms sq-meta">{hits}</span><span class="sq-action">Matchup</span></div>
</summary><div class="sq-body">
<div>{_h(r["why"])}</div>
<div class="sq-spacer"><span class="sq-gold">Risk</span> · {_h(r["risk"])}</div>
<div class="sq-meta sq-spacer"><b>Role</b> · {_h(r["role"])}</div>
<div class="sq-meta"><b>Opposing goalie</b> · {_h(r["goalie"])}</div>
<div class="sq-meta sq-spacer">{_h(parts)}</div>
<div class="sq-key">Form at this line</div>{form}
<div class="sq-key">Player usage and chances</div>{player}
<div class="sq-meta">Prior 5 covers the five games immediately before L5. On-ice xG measures
the team's chances while this player is on the ice.</div>
<div class="sq-key">Both sides of the matchup</div>{matchup}
<div class="sq-meta">Power-play and penalty-kill chance rates use 5v4 and 4v5 respectively.
Official conversion rates count all power plays. A dash means unavailable.</div>
<div class="sq-links">{_link(f'{r["book"]} {r["price"]:+d} · {_time(r["observed"])}', r["url"])} {sources}</div>
</div></details>"""


def _listing(rows):
    if not rows:
        return '<div class="sq-panel sq-body">No ranked plays for this selection. See game coverage above.</div>'
    return "".join(_card(r) for r in rows)


def _frame(body):
    return _STYLE + f'<div class="ssq-slate">{body}</div>'


def slate_html(slate):
    """Standalone fragment. Show each top-three play once, with both ranks."""
    rows = slate["rows"]
    blocks = [_intro(slate), "<h3>Top three overall</h3>", _listing(rows[:3])]
    for prop in slate["props"]:
        top = [r for r in rows if r["prop"] == prop and r["prop_rank"] <= 3]
        blocks.append(f"<h3>{_h(prop)} · Top three</h3>")
        if not top:
            blocks.append(_listing([]))
            continue
        for row in top:
            if row["rank"] <= 3:
                blocks.append(
                    f'<div class="sq-panel sq-body">#{row["prop_rank"]:d} · {_h(row["player"])}'
                    f' · See #{row["rank"]:d} overall above {_sample_badge(row)}</div>'
                )
            else:
                blocks.append(_card(row))
    return _frame("".join(blocks))


def _render(st, slate):
    st.html(_frame(_intro(slate)))
    rows = slate["rows"]
    if not rows:
        st.info("No plays ranked for this slate. See game coverage above.")
        return
    prefix = "ssq_rank_" + slate["date"]
    markets, games, players = st.columns(3)
    market = markets.selectbox(
        "Rank by prop", ["Overall", "Prop leaders", *slate["props"]], key=prefix + "_prop"
    )
    game = games.selectbox(
        "Matchup", ["All games", *(g["game"] for g in slate["games"])], key=prefix + "_game"
    )
    eligible = [
        r
        for r in rows
        if (
            market == "Overall" or r["prop"] == market or (market == "Prop leaders" and r["prop_rank"] == 1)
        )
        and (game == "All games" or r["game"] == game)
    ]
    names = {r["id"]: f'{r["player"]} · {r["team"]}' for r in eligible}
    suffix = f"{prefix}_{market}_{game}"
    player = players.selectbox(
        "Player",
        [None, *sorted(names, key=names.get)],
        format_func=lambda k: names.get(k, "All players"),
        key=suffix + "_player",
    )
    selected = [r for r in eligible if player is None or r["id"] == player]
    start = 0
    if len(selected) > _PAGE_SIZE:
        start = st.selectbox(
            "Show ranked plays",
            list(range(0, len(selected), _PAGE_SIZE)),
            format_func=lambda i: f"{i+1}–{min(i+_PAGE_SIZE,len(selected))} of {len(selected)}",
            key=f"{suffix}_{player}_page",
        )
    st.html(_frame(_listing(selected[start : start + _PAGE_SIZE])))


def render_slate(slate):
    """Filter the stored order without re-ranking, refetching or grading."""
    import streamlit as st

    st.fragment(_render)(st, slate)
