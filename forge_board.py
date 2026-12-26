"""Read-only cards. Render only matches frozen before the listed start."""
from base64 import b64encode
from functools import lru_cache
from html import escape
import json
from pathlib import Path

import pandas as pd

import forge_live as core
import forge_trials as trial
from hot_players import display_form_log, matchup, number, player_id, text, windows

MARKETS = {"Points 0.5": ("Points", 0.5), "Points 1.5": ("Points", 1.5),
           "Assists 0.5": ("Assists", 0.5), "Goals 0.5": ("Goal", 0.5),
           "Shots 2.5": ("SOG", 2.5), "Power play 0.5": ("PPP", 0.5)}
LABEL = {"Points": "Points", "SOG": "Shots on goal", "Assists": "Assists",
         "Goal": "Goals", "PPP": "Power-play points"}
RULE = {r[0]: r for r in core.RULES + trial.RULES}
BASE = Path(__file__).resolve().parent
STUDY = json.loads((BASE / "forge_study.json").read_text(encoding="utf-8"))
for name, _, _, _, key, _ in core.RULES:
    STUDY[name] = {period: line for k, period, *line in core.HISTORY if k == key}
PERIODS = {"S1": "Oct 13–Nov 3", "S2": "Nov 4–25", "S3": "Nov 27–Dec 22",
           "Current": "Nov 27–Dec 18", "Full": "Full study"}
CT = "America/Chicago"
GRADE_COLS = set(("Date Game_ID Player_ID Resolved_Game_ID Resolved_Player_ID Grade_Status "
                  "Odds_Checked_UTC StartTimeUTC Frozen_At_UTC Forge_Version Forge_UTC Forge_Matches "
                  "Forge_Trial_Version Forge_Trial_UTC Forge_Trial_Matches").split())
GRADE_COLS.update("Actual_" + market for market in LABEL)


def esc(value):
    return escape(text(value), quote=True)


def trial_results(frame):
    settled = {r["Move"]: r for r in trial.returns(frame)}
    return [settled.get(name, {"Move": name, "Status": status, "Record": "Pending",
            "Hit": "—", "BE": "—", "Players": None, "Games": None,
            "Units": None, "ROI": "—"}) for name, status in trial.STATUS.items()]


@lru_cache(maxsize=96)
def _read_grades(path, stamp, size):
    return pd.read_csv(path, usecols=GRADE_COLS.__contains__, low_memory=False)


@lru_cache(maxsize=3)
def _performance(files):
    frames, dates, issues = [], [], []
    for path, stamp, size in files:
        try:
            grades = _read_grades(path, stamp, size)
            if not {"Game_ID", "Date", "Grade_Status", "Player_ID"} <= set(grades):
                raise ValueError
            frames.append(grades)
            dates.append(path.name[8:18])
        except (OSError, ValueError):
            issues.append(path.name[8:18])
    metrics = {}
    if frames:
        joined = pd.concat(frames, ignore_index=True)
        metrics = {m["Move"]: m for m in core.returns(joined) + trial.returns(joined)}
    return metrics, dates, issues


def forward(day, directory=Path("output/graded")):
    files = []
    for path in sorted(directory.glob("tracker_????-??-??_GRADED.csv")):
        if "2026-12-19" <= path.name[8:18] < day:
            stat = path.stat()
            files.append((path, stat.st_mtime_ns, stat.st_size))
    return _performance(tuple(files))


def _priority(item):
    name = item[0]
    h, n = STUDY[name]["Full"][:2]
    return {"Core": 2, "Forward test": 1, "Watch": 0}[trial.STATUS.get(name, "Core")], h / n, n


def _time(v):
    return pd.to_datetime(text(v), utc=True, errors="coerce")


def _applies(market, kind, line):
    return market is None or market == kind or market == (kind, line)


def selections(frame, now, market=None, view="All matches"):
    day = now.tz_convert(CT).date().isoformat()
    groups, gaps = {}, set()
    fields = set()
    for row in frame.to_dict("records"):
        if text(row.get("Date"))[:10] != day or not now < _time(row.get("StartTimeUTC")):
            continue
        game, pid = player_id(row.get("Game_ID")), player_id(row.get("Player_ID"))
        if not (game and pid and text(row.get("Player"))):
            continue
        if text(row.get("Odds_Name_Ambiguous")).lower() in {"true", "1", "1.0", "yes"}:
            continue
        if text(row.get("Lineup_Status")).lower() == "not dressed":
            continue
        checked = _time(row.get("Odds_Checked_UTC"))
        if not checked <= now:
            continue
        if text(row.get("Forge_Version")) == core.VERSION:
            gaps.update({"skaters", "teams", "goalies", "official"} -
                        set(text(row.get("Forge_Sources")).split(",")))
        else:
            gaps.add("untagged rows")
        if text(row.get("Forge_Trial_Version")) == trial.VERSION:
            try:
                payload = json.loads(row["Forge_Trial_Inputs"])
                if isinstance(payload, dict):
                    fields.update(k for k, v in payload.items() if number(v) is not None)
            except (TypeError, ValueError, KeyError):
                pass
        for engine, column in ((core, "Forge_UTC"), (trial, "Forge_Trial_UTC")):
            if ((engine is core and view == "Forward tests only") or
                    (engine is trial and view == "Core only")):
                continue
            if not checked <= _time(row.get(column)) <= now:
                continue
            for name, kind, line, price, book in engine.saved(row):
                if view == "Forward tests only" and trial.STATUS.get(name) != "Forward test":
                    continue
                if trial.STATUS.get(name) == "Parked" or not _applies(market, kind, line):
                    continue
                if not text(book):
                    continue
                groups.setdefault((game, pid, kind, line), {})[name] = (name, price, book, row)
    ordered = [sorted(group.values(), key=_priority, reverse=True) for group in groups.values()]
    ordered.sort(key=lambda group: _priority(group[0]), reverse=True)
    return ([g for g in ordered if _priority(g[0])[0]],
            [g for g in ordered if not _priority(g[0])[0]], gaps, fields)


def _color(value):
    return "fg-neg" if str(value).startswith("-") else "fg-pos"


def _history(name):
    rows = []
    for period in ("Full", "S1", "S2", "S3", "Current"):
        if period not in STUDY[name]:
            continue
        h, n, games, units, roi, be, players = STUDY[name][period]
        rows.append(f'<div class="fg-record"><b>{PERIODS[period]}</b><span>{h}/{n} · {h/n:.1%} · BE {be:.1f}%'
                    f'<br>{players} players · {games} games · <em class="{_color(roi)}">'
                    f'{units:+.2f}u · {roi:+.1f}% ROI</em></span></div>')
    return "".join(rows)


def _inspect(item, metrics):
    name, price, book, row = item
    _, kind, _, floor, expression, why = RULE[name]
    status = trial.STATUS.get(name, "Core")
    gate = "" if kind == "PPP" else "Green · "
    if floor:
        gate += f"confidence ≥{floor} · "
    if name == "Siege Chorus":
        why += (". 4v5 shots allowed/60 ≥52.8 season or ≥53.3 L10 or L10 xGA/60 ≥7.82."
                " L10 PK minutes/game ≥3.7 or times shorthanded/game ≥3.1.")
    saved = ""
    if name in trial.STATUS:
        try:
            values = json.loads(row["Forge_Trial_Inputs"])
            actual = []
            for test in expression.split(" & "):
                field = test.split(">=")[0].split("<=")[0]
                value = number(values.get(field))
                actual.append("—" if value is None else f"{value:.4f}".rstrip("0").rstrip("."))
            saved = '<div>Saved values in rule order · ' + " / ".join(actual) + '</div>'
        except (TypeError, ValueError, KeyError, AttributeError):
            pass
    cutoff = "Dec 22" if name in trial.STATUS else "Dec 18"
    m = metrics.get(name)
    result = "No settled matches loaded"
    if m:
        result = (f'{m["Record"]} · {m["Hit"]} · BE {m["BE"]}<br>{m["Players"]} players · '
                  f'{m["Games"]} games · <em class="{_color(m["ROI"])}">{m["Units"]:+.2f}u · {m["ROI"]} ROI</em>')
    return (f'<div class="fg-detail"><b>{name}  /  {status}</b> · {price:+.0f} {esc(book)}'
            f'<div>{gate}{why}</div>{saved}<div class="fg-record"><b>Forward</b><span>{result}</span></div>'
            f'<div class="fg-tiny">Historical study through {cutoff}</div>{_history(name)}</div>')


def _form(row, kind, line):
    try:
        form = windows(display_form_log(row), kind, line, text(row["Date"])[:10])
    except (ValueError, TypeError, KeyError, AttributeError):
        form = None
    parts = []
    for w in ("L5", "L10", "L20"):
        data = (form or {}).get(w)
        mark = "—"
        if data and data["complete"]:
            mark = f'{data["hits"]}/{data["known"]} <small>{data["rate"]:.0f}%</small>'
        parts.append(f'<div><span>{w}</span><b>{mark}</b></div>')
    return '<div class="fg-form">' + "".join(parts) + '</div>'


def _card(group, metrics, pp_context=True):
    name, price, book, row = group[0]
    _, kind, line, *_ = RULE[name]
    status = trial.STATUS.get(name, "Core")
    be = 1 / (1 + (price / 100 if price > 0 else -100 / price))
    time = _time(row["Odds_Checked_UTC"]).tz_convert(CT).strftime("%I:%M %p").lstrip("0")
    h, n, _, units, roi, *_ = STUDY[name]["Full"]
    tag = "fg-trial" if status != "Core" else ""
    date = "Dec 18" if status == "Core" else "Dec 22"
    m = metrics.get(name)
    outcome = '<span>Awaiting grades</span>'
    if m:
        outcome = (f'<span>{m["Record"]} · {m["Hit"]}</span><em class="{_color(m["ROI"])}">'
                   f'{m["Units"]:+.2f}u · {m["ROI"]} ROI</em>')
    goalie = esc(row.get("Opp_Goalie")) or "Pending"
    state = esc(row.get("Opp_Goalie_Status"))
    if state:
        goalie += " · " + state
    pp = core.pp_panel(row) if kind == "PPP" and pp_context else ""
    inspect = "".join(_inspect(item, metrics) for item in group)
    extra = f" · {len(group)} moves" if len(group) > 1 else ""
    if any(trial.STATUS.get(item[0]) == "Forward test" for item in group[1:]):
        extra += " · forward test"
    return f"""<article class="fg-card {tag}">
    <div class="fg-bar"><span class="fg-kicker">{status}</span><span class="fg-move">{name}</span>
    <span class="fg-game">{esc(matchup(row))}</span></div>
    <div class="fg-main"><div><div class="fg-player">{esc(row.get('Player'))}</div>
    <div class="fg-market">{esc(row.get('Team'))} <i> / </i> Over {line} {LABEL[kind]}</div></div>
    <div class="fg-price"><b>{price:+.0f}</b><div>{esc(book)} · BE {be:.1%}</div></div></div>
    {_form(row,kind,line)}
    <div class="fg-goalie"><span>Opp goalie</span> {goalie}</div>
    {pp}
    <div class="fg-stats"><div><span>Forward</span>{outcome}</div>
    <div><span>Study · {date}</span><span>{h}/{n} · {h/n:.1%}</span>
    <em class="{_color(roi)}">{units:+.2f}u · {roi:+.1f}% ROI</em></div></div>
    <details><summary>Inspect{extra}<small>Price saved {time} CT</small></summary>
    {inspect}</details></article>"""


@lru_cache(maxsize=2)
def _css(hero):
    css = (BASE / "forge_board.css").read_text(encoding="utf-8")
    if hero:
        artwork = b64encode((BASE / "forge_anvil.jpg").read_bytes()).decode("ascii")
        css = css.replace("ARTWORK", f"url(data:image/jpeg;base64,{artwork})")
    else:
        css = css.replace("ARTWORK", "none")
    return '<style>' + css + '</style>'


def _heading(day, cards, compact):
    games = len({player_id(group[0][3]["Game_ID"]) for group in cards})
    stamp = pd.Timestamp(day).strftime("%a · %b %d").upper()
    count = f'{len(cards)} {"card" if len(cards)==1 else "cards"} <i> / </i> {games} {"game" if games==1 else "games"}'
    if compact:
        return f'<div class="fg-short"><b>THE FORGE</b><span>{count}</span></div>'
    return f"""<div class="fg-hero">
    <div class="fg-crest"><svg width="34" height="26" viewBox="0 0 54 40" fill="currentColor" aria-hidden="true">
    <path d="M2 10h14V6h31v5h5v6H39c-5 2-7 7-5 10l8 5v3H14v-3l8-5c2-4 0-7-4-9C9 18 5 15 2 10Z"/>
    <path d="M4 35 22 17l2 3L7 38ZM39 15l12 19-3 3-14-19ZM8 2l3 6-5-3ZM22 0l-1 5-2-4Z"/></svg>
    WARLORD <span>HOCKEY</span></div>
    <div class="fg-title">THE FORGE</div>
    <div class="fg-date">{stamp} <i> / </i> {count}</div></div>"""


def board_html(frame, *, now=None, market=None, compact=False, folded=False,
               standalone=False, grade_dir=Path("output/graded"), view="All matches", through=None):
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    day = now.tz_convert(CT).date().isoformat()
    if not "2026-12-19" <= day < "2027-05-01":
        return "Forge is available for the 2026–27 regular season." if standalone else ""
    cards, watch, gaps, fields = selections(frame, now, market, view)
    if compact and not cards and not watch:
        return ""
    warnings = []
    if "untagged rows" in gaps:
        warnings.append("Some players have no saved Forge evaluation.")
        gaps.remove("untagged rows")
    if gaps:
        warnings.append("Missing sources · " + ", ".join(sorted(gaps)))
    if day >= trial.START and not frame.empty and view != "Core only":
        needs = []
        for name, kind, line, _, expr, _ in trial.RULES:
            if view == "Forward tests only" and trial.STATUS[name] != "Forward test":
                continue
            if trial.STATUS[name] == "Parked" or not _applies(market, kind, line):
                continue
            if any(c.split(">=")[0].split("<=")[0] not in fields for c in expr.split(" & ")):
                needs.append(name)
        if needs and "Date" in frame and "StartTimeUTC" in frame and frame["Date"].astype(str).str[:10].eq(day).any():
            if any(now < _time(t) for t in frame["StartTimeUTC"]):
                warnings.append("Incomplete trial inputs for this view · " + ", ".join(needs))
    metrics, dates, issues = {}, [], []
    if cards or watch:
        try:
            metrics, dates, issues = forward(day, grade_dir)
        except (OSError, ValueError, TypeError, KeyError):
            warnings.append("Forward grades unavailable. See Results for details.")
    if issues:
        warnings.append("Could not load grades · " + ", ".join(issues))
    if (cards or watch) and through and "2026-12-19" <= str(through) < day and str(through) not in dates:
        warnings.append(f"Forward grades lag the published results through {through}. Open Results to sync.")
    body = _heading(day, cards, compact)
    if standalone:
        if view == "All matches":
            body += ('<div class="fg-legend"><strong>8 core moves</strong><span>3 forward tests</span>'
                     '<span>2 in Inspect</span><span>1 tracking only</span></div>')
        else:
            body += f'<div class="fg-legend"><strong>{esc(view)}</strong></div>'
    body += "".join(f'<div class="fg-warn">{esc(msg)}</div>' for msg in warnings)
    if cards:
        body += '<div class="fg-grid">' + "".join(_card(g, metrics, not folded) for g in cards) + '</div>'
    else:
        body += '<div class="fg-empty">No pregame cards for this view. Only saved matches before puck drop appear here.</div>'
    if watch:
        body += (f'<details class="fg-watch"><summary>Inspect · watch only ({len(watch)})</summary>'
                 '<div class="fg-grid">' + "".join(_card(g, metrics) for g in watch) + '</div></details>')
    coverage = (f"Forward results from {len(dates)} loaded {'slate' if len(dates)==1 else 'slates'} through {dates[-1]}. " if dates else "")
    body += (f'<div class="fg-note">{coverage}Form is for this exact line. Study records describe past matches, '
             'not player probabilities. One card per player, game and prop. Inspect for overlapping moves. '
             'Changes compare the last five games with the prior five. Data from MoneyPuck and NHL game reports.</div>')
    if folded:
        body = (f'<details class="fg-fold"><summary>Forge · {len(cards)} pregame cards · separate from this board’s filters</summary>'
                + body + '</details>')
    return _css(not compact) + '<section class="fg-wrap"><div class="fg-board">' + body + '</div></section>'


def render(st, frame, **options):
    markup = board_html(frame, **options)
    if markup:
        st.html(markup)

