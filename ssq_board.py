"""Independent SSQ page. Only SSQ data is read or rendered here."""
import json
from datetime import datetime, timedelta
from html import escape

import requests
import streamlit as st

from ssq_grading import _utc
from ssq_reports import COMBO_KINDS, check_report, combo_record, reports
from ssq_store import ROOT, CT, check_lock, local_locks, local_results, replay
from ssq_rankings import unpack, mark_tickets
from ssq_slate_view import render_slate

_BASE = "https://raw.githubusercontent.com/spillja89/Warlord-NHL-Prop-Tool/launch/2026-warlord-readiness/ssq"
_MARKET = {"Goal": "goals", "Points": "points", "Assists": "assists",
           "PPP": "power-play points", "SOG": "shots on goal"}


@st.cache_data(ttl=120, show_spinner=False)
def _get(path, bucket):
    r = requests.get(f"{_BASE}/{path}", params={"v": bucket}, timeout=(2, 4))
    if r.status_code == 404 and path.startswith(("locks/", "reports/", "rankings/")):
        return None
    r.raise_for_status()
    return r.json()


def _load(now):
    today = now.date()
    results, locks = local_results(), local_locks()
    offline = False
    bucket = int(now.timestamp()) // 120
    try:
        remote = _get("results.json", bucket)
        if remote["slates"].keys() >= results["slates"].keys():
            replay(remote, locks)
            results = remote
        for d in (today, today - timedelta(days=1)):
            day = d.isoformat()
            if day not in locks and day not in results["slates"]:
                doc = _get(f"locks/{day}.json", bucket)
                if doc is not None:
                    locks[day] = check_lock(doc, day)
    except (requests.RequestException, ValueError, KeyError, TypeError):
        offline = True
    return (*replay(results, locks), offline, results.get("reports", {}))


def _pct(v):
    return "—" if v is None else f"{v:.1f}%"


def _time(stamp):
    return _utc(stamp).astimezone(CT).strftime("%I:%M %p CT").lstrip("0")


def _leg(leg):
    return f"{leg['player']} · Over {float(leg['line']):g} {_MARKET[leg['market']]}"


def _net(t):
    return "—" if t["units"] is None else f"{t['units']:+.2f}u"


def _stats(totals):
    t = totals[-1]
    fields = [("Record", f"{t['wins']}–{t['losses']}"), ("Hit rate", _pct(t["hit_pct"])),
              ("Avg. break-even", _pct(t["be_pct"])), ("Net units", _net(t)),
              ("ROI", _pct(t["roi_pct"]))]
    tiles = "".join(f'<div style="flex:1 0 105px"><div style="color:#adc1d6;font-size:.85rem">'
                    f'{k}</div><div style="font-size:1.65rem;font-weight:750;color:#fff">{v}</div></div>'
                    for k, v in fields)
    st.markdown(
        '<div style="background:linear-gradient(115deg,#102032,#192f45);border-radius:16px;'
        'padding:22px 26px;margin:0 0 14px;border-top:4px solid #44dfb4">'
        '<div style="color:#79f0c8;font-weight:760;font-size:.8rem;letter-spacing:.12em">'
        f'PRICED PICKS · ALL SLATES &nbsp; / &nbsp; {t["bets"]} SETTLED &nbsp; · &nbsp; {t["pending"]} PENDING</div>'
        f'<div style="display:flex;flex-wrap:wrap;gap:16px;margin-top:16px">{tiles}</div></div>',
        unsafe_allow_html=True)
    if t["invalid"]:
        st.warning(f'{t["invalid"]} ticket(s) failed a lock check and are excluded.')
    st.caption("One unit per priced ticket. Hit rate, average break-even and ROI use settled wins and losses only.")


def _analysis(day, group):
    """Only attach an entire pregame supplement to the matching frozen slate."""
    path = ROOT / "analysis" / f"{day}.json"
    if not group or not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf8"))
        cases = {s["id"]: s for s in data["stories"]}
        if (data["date"] != day or len(cases) != len(data["stories"])
                or set(cases) != {t["id"] for t in group}):
            return {}
        for t in group:
            s = cases[t["id"]]
            leg, = t["legs"]
            if (data["locked_utc"] != t["locked_utc"] or t["date"] != day
                    or not _utc(t["locked_utc"]) <= _utc(data["written_utc"]) < _utc(leg["start_utc"])
                    or s["book"] != t["book"] or s["price"] != t["odds"]
                    or any(s[k] != leg[k] for k in ("player", "player_id", "game", "game_id", "market", "line"))):
                return {}
            if not all(s[k] for k in ("tag", "intro", "forms", "trend", "sections", "origin",
                                      "matchup", "price_text", "marketnote", "test", "sources")):
                return {}
            for key, cols in (("forms", 4), ("trend", 3), ("sections", 2), ("matchup", 6),
                              ("profile", 8), ("sources", 2)):
                if any(len(r) != cols for r in s.get(key, [])):
                    return {}
        return data
    except (TypeError, KeyError, ValueError, OSError):
        return {}


def _table(headings, rows):
    # Preserve the team names and rate units on narrow screens.
    header = "".join(f'<th scope="col">{escape(h)}</th>' for h in headings)
    cells = "".join("<tr>" + "".join(f'<td>{escape(str(v))}</td>' for v in row)
                    + "</tr>" for row in rows)
    st.markdown('<div style="overflow-x:auto;margin:0 0 12px"><table style="font-size:.88rem;'
                f'width:100%;white-space:nowrap"><thead><tr>{header}</tr></thead>'
                f'<tbody>{cells}</tbody></table></div>', unsafe_allow_html=True)


def _evidence(s):
    st.markdown(f'**{s["tag"]}** · {s["origin"]}')
    st.caption("Pregame follow-up after the pick was locked")
    st.write(s["intro"])
    with st.expander(f'Why I picked {s["player"]} · matchup, testing and price'):
        st.markdown("**Hit rate at the locked line**")
        _table(["Window", "Hits", "Rate", "Average"], s["forms"])
        st.markdown("**What changed across two separate ten-game stretches**")
        _table(["Metric", "Prior 10", "Last 10"], s["trend"])
        for i, (title, detail) in enumerate(s["sections"]):
            if i == 1:
                st.markdown("**Both sides of the matchup · per 60 minutes**")
                _table(["Team rate", "Season", "L20", "Prior 10", "L10", "L5"], s["matchup"])
                st.caption("On-ice xGF measures team chances with the player on the ice. "
                           "Team PP and PK rates use 5v4 and 4v5 respectively.")
            st.markdown(f"**{title}**")
            st.write(detail)
        st.markdown("**Why this price**")
        st.write(s["price_text"])
        st.caption(s["marketnote"])
        st.markdown("**What the historical test covers**")
        st.write(s["test"])
        if s.get("profile"):
            _table(["Siege Chorus", "W/N", "Hit", "Avg. BE", "Players", "Games", "Units", "ROI"],
                   s["profile"])
            st.caption("Historical Forge results only. The full sample includes the recent period. "
                       "SSQ grades only the original tickets.")
        st.caption(" · ".join(f"[{label}]({url})" for label, url in s["sources"]))


def _card(t, story=None):
    state = t["status"]
    color = {"WIN": "#80efc1", "LOSS": "#ffb2af", "PENDING": "#ffda82"}.get(state, "#e6edf6")
    name = _leg(t["legs"][0]) if len(t["legs"]) == 1 else f'{len(t["legs"])}-leg parlay'
    outcome = state.title() + ("  ·  " + _net(t) if t["units"] is not None else "")
    with st.container(border=True):
        st.markdown(
            '<div style="display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap">'
            f'<div style="font-size:.83rem;letter-spacing:.08em;font-weight:700">{t["category"].upper()}'
            f' &nbsp; / &nbsp; LOCKED {_time(t["locked_utc"])}</div>'
            f'<div style="padding:4px 13px;background:#112639;border-radius:18px;font-size:.88rem;'
            f'font-weight:750;color:{color}">{outcome}</div></div>'
            f'<div style="font-size:1.22rem;font-weight:750;margin:10px 0 3px">{escape(name)}</div>'
            f'<div><b>{t["odds"]:+d}</b> · {escape(t["book"])} &nbsp; · &nbsp; '
            f'Break-even <b>{_pct(t["be_pct"])}</b></div>', unsafe_allow_html=True)
        for i, leg in enumerate(t["legs"]):
            result = t["leg_results"][i] if t["leg_results"] else {}
            actual = result.get("actual")
            parts = ([_leg(leg)] if len(t["legs"]) > 1 else []) + [leg["game"], _time(leg["start_utc"])]
            if actual is not None:
                parts.append(f'Final {actual} {_MARKET[leg["market"]]}')
            elif result.get("status") == "VOID":
                parts.append(result["reason"])
            st.caption(" · ".join(parts))
        if story:
            _evidence(story)
        else:
            st.write(t["rationale"])
        if state == "INVALID" or "void" in t.get("reason", "").lower():
            st.caption(t["reason"])
        with st.expander("Price and grading details"):
            if story:
                st.caption("Original note at lock")
                st.write(t["rationale"])
            st.write(f'1u risked · Ticket {t["id"]} · [Price source]({t["source"]})')
            for leg in t["legs"]:
                st.caption(f'{leg["player"]} · Price checked {_time(leg["odds_utc"])} · '
                           f'[NHL game](https://www.nhl.com/gamecenter/{leg["game_id"]})')
            if t["category"] == "Parlay":
                st.caption("Graded once at the quoted price for the whole parlay.")


def _load_combos(now, saved):
    docs = reports()
    today = now.date().isoformat()
    if today not in docs and today not in saved:
        try:
            fresh = _get(f"reports/{today}.json", int(now.timestamp()) // 120)
            if fresh:
                docs[today] = check_report(fresh, today)
        except requests.RequestException:
            st.caption("Couldn’t check for today’s new combos. Showing saved reports only.")
    return combo_record(docs, saved)


def _wl(t):
    return f'{t["wins"]}–{t["losses"]}'


def _combo_score(t):
    n = t["wins"] + t["losses"]
    return f'{t["wins"]}/{n} hit' if n else "Awaiting results"


def _combo_banner(record):
    totals = record["totals"]
    overall = totals["Overall"]
    latest = next(((day, data) for day, data in record["days"].items()
                   if any(s in ("Hit", "Miss") for s in data["outcomes"].values())), None)
    if not latest and not (overall["pending"] or overall["review"]):
        return
    detail = f'{overall["pending"]} pending'
    if overall["review"]:
        detail += f' · {overall["review"]} under review'
    tiles = ""
    for kind in ("Overall", *COMBO_KINDS):
        row = totals[kind]
        label = "All combos" if kind == "Overall" else kind
        score = _wl(row) if row["wins"] + row["losses"] else "—"
        rate = _pct(row["hit_pct"]) if row["hit_pct"] is not None else "No decisions"
        tiles += (
            '<div style="flex:1 0 112px"><div style="color:#c2cfdf;font-size:.86rem">'
            f'{label}</div><strong style="font-size:1.4rem;color:white">{score}</strong>'
            f'<span style="margin-left:10px;color:#d8e2ef;font-size:.9rem">{rate}</span></div>')
    line = ""
    if latest:
        day, data = latest
        date_text = datetime.fromisoformat(day).strftime("%b %d, %Y").replace(" 0", " ")
        statuses = " &nbsp; · &nbsp; ".join(
            f'{kind} {data["outcomes"][kind]}' for kind in COMBO_KINDS if kind in data["outcomes"])
        line = ('<div style="border-top:1px solid #ffffff30;padding-top:10px;margin-top:14px;'
                'font-size:.94rem;color:#e2e8f0">'
                f'<b style="color:#ffda82">{date_text} · {_combo_score(data["totals"]["Overall"])}</b>'
                f' &nbsp; {statuses}</div>')
    st.markdown(
        '<div style="background:linear-gradient(115deg,#102032,#192f45);border-radius:16px;'
        'padding:17px 26px;margin:0 0 10px;border-top:4px solid #ffda82">'
        '<div style="display:flex;flex-wrap:wrap;justify-content:space-between;gap:4px">'
        '<b style="color:#ffda82;font-size:.82rem;letter-spacing:.1em">PARLAYS &amp; SGPs · ALL SLATES</b>'
        f'<span style="color:#d8e2ef;font-size:.9rem">{detail}</span></div>'
        f'<div style="display:flex;flex-wrap:wrap;gap:12px;margin-top:10px">{tiles}</div>{line}</div>',
        unsafe_allow_html=True)
    st.caption("Each three-leg ticket counts once. Only settled tickets count toward the hit rate. "
               "Combos without a saved ticket price have no units or ROI.")


def _combo_history(record):
    rows = []
    for day, data in record["days"].items():
        if not data["outcomes"]:
            continue
        t = data["totals"]["Overall"]
        rows.append({"Date": day, **{k: data["outcomes"].get(k, "—") for k in COMBO_KINDS},
                     "W–L": _wl(t), "Hit rate": _pct(t["hit_pct"]),
                     "Pending": t["pending"], "Review": t["review"]})
    if not rows:
        return
    st.subheader("Parlays & SGPs by date")
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption("Open Top props & parlays and choose a date to see all three legs of each ticket.")


def _rankings(now, tickets):
    today = now.date().isoformat()
    saved = {p.stem for p in (ROOT / "rankings").glob("????-??-??.json")}
    days = sorted(saved | {today} | {t["date"] for t in tickets}, reverse=True)
    day = st.selectbox("Ranking date", days, key="ssq_ranking_day",
                       format_func=lambda d: ("Today · " if d == today else "") + d)
    path = ROOT / "rankings" / (day + ".json")
    try:
        if path.is_file():
            doc = json.loads(path.read_bytes())
        elif day == today:
            doc = _get("rankings/" + day + ".json", int(now.timestamp()) // 120)
        else:
            doc = None
        if not doc:
            st.info("No matchup rankings published for this date. Earlier picks keep their original records.")
            return
        slate = unpack(doc, day)
        mark_tickets(slate, tickets)
        st.caption(f'Prices captured {_time(slate["observed"])} · Lineups and goalies checked '
                   f'{_time(slate["roles_observed"])} · Pregame snapshot. Prices can change.')
        if any(row["locked"] for row in slate["rows"]):
            st.caption("On locked card marks the same player and line. The ticket price in Picks by date governs grading.")
        render_slate(slate)
    except (OSError, requests.RequestException, KeyError, TypeError, ValueError, IndexError, AttributeError):
        st.warning("Couldn’t verify these rankings. Locked picks and grades are still available.")


def render():
    now = datetime.now(CT)
    st.title("SSQ 2.0 Picks")
    st.caption("Independent NHL picks · Prices frozen before puck drop · All times Central")
    try:
        tickets, totals, offline, saved = _load(now)
    except (KeyError, TypeError, ValueError, OSError):
        st.error("The SSQ records could not be verified. Totals are withheld until the files agree.")
        return
    if offline:
        st.warning("Couldn’t check the latest SSQ files. Showing the saved copy.")
    _stats(totals)
    combos = None
    try:
        combos = _load_combos(now, saved)
    except (KeyError, ValueError, OSError, TypeError, IndexError):
        st.warning("Couldn’t verify the combo reports. Their record is withheld until the files agree.")
    if combos:
        _combo_banner(combos)
    slate, rankings, report, record = st.tabs(["Picks by date", "Slate rankings", "Top props & parlays", "Results and history"])
    with slate:
        today = now.date().isoformat()
        days = sorted({today, *(t["date"] for t in tickets)}, reverse=True)
        day = st.selectbox("Slate", days, key="ssq_day",
                           format_func=lambda d: ("Today · " if d == today else "") + d)
        group = [t for t in tickets if t["date"] == day]
        if not group:
            st.info("No SSQ picks locked for this slate. A day with no picks adds no bets or losses.")
        analysis = _analysis(day, group)
        cases = {s["id"]: s for s in analysis.get("stories", [])}
        if analysis:
            st.caption(f'Expanded pregame analysis added {_time(analysis["written_utc"])} · '
                       'The original note is under Price and grading details.')
            expanded = ROOT / "analysis" / f"{day}.html"
            if expanded.is_file():
                st.download_button("Download the picks, game logs and matchup report", expanded.read_bytes(),
                                   file_name=f"SSQ-{day}-Expanded.html", mime="text/html",
                                   key=f"ssq_main_download_{day}")
        for t in group:
            _card(t, cases.get(t["id"]))
    with rankings:
        _rankings(now, tickets)
    with report:
        try:
            if combos:
                _reports(combos)
            else:
                st.info("Combo reports are unavailable.")
        except (KeyError, ValueError, OSError, TypeError, IndexError):
            st.warning("The latest SSQ write-up could not be verified. The paper record is separate.")
    with record:
        if combos:
            _combo_history(combos)
        st.subheader("Priced tickets by type")
        st.dataframe([{"Type": t["category"], "W–L": f'{t["wins"]}–{t["losses"]}',
                       "Hit rate": _pct(t["hit_pct"]), "Avg. BE": _pct(t["be_pct"]),
                       "Net": _net(t), "ROI": _pct(t["roi_pct"]), "Pending": t["pending"],
                       "Void": t["void"], "Invalid": t["invalid"]} for t in totals
                      if t["category"] != "Parlay" or any(x["category"] == "Parlay" for x in tickets)],
                     hide_index=True, width="stretch")
        if tickets:
            st.subheader("All priced tickets")
            st.dataframe([{"Date": t["date"], "Type": t["category"],
                           "Pick": " + ".join(map(_leg, t["legs"])), "Book": t["book"],
                           "Odds": f'{t["odds"]:+d}', "BE": _pct(t["be_pct"]),
                           "Status": t["status"].title(), "Net": _net(t)} for t in tickets],
                         hide_index=True, width="stretch")
    st.caption("Paper record only. Morning grading uses official NHL scores and scoring credits. "
               "Unresolved players remain pending. A parlay counts as one ticket. "
               "SSQ records stay separate from Warlord, Played and Tail.")


def _reports(record):
    days = record["days"]
    if not days:
        st.info("No pregame reports yet.")
        return
    day = st.selectbox("Pregame report", list(days), key="ssq_report_date")
    data = days[day]
    doc, refs, outcomes = data["doc"], data["refs"], data["outcomes"]
    if outcomes:
        t = data["totals"]["Overall"]
        st.markdown(f'**{day} · {_combo_score(t)}** · {t["pending"]} pending · {t["review"]} under review')
    by_id = {t["id"]: t for t in doc["tickets"]}
    st.caption(f'Frozen {_time(doc["locked_utc"])} · Standalone prices checked pregame · '
               'Combo outcomes are tracked separately. Only priced tickets in Picks by date count toward ROI.')
    path = ROOT / "reports" / f"{day}.html"
    if path.is_file():
        st.download_button("Download the original props and parlays report", path.read_bytes(),
                           file_name=f"SSQ-{day}.html", mime="text/html", key=f"ssq_download_{day}")
    st.subheader("Top pick for each prop")
    rows = []
    for key in doc["top"]:
        t, ref = by_id[key], refs[key]
        leg = t["legs"][0]
        a, b, c = t["hits"]
        rows.append({"Pick": _leg(leg), "Matchup": leg["game"], "Odds": f'{t["odds"]:+d}',
                     "Book": t["book"], "BE": _pct(ref["be_pct"]), "L5": f"{a}/5",
                     "L10": f"{b}/10", "L20": f"{c}/20", "Result": ref["status"].title()})
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption("Recent hit rates use the games before the lock. Repeated players share the same matchup risk.")
    st.subheader("Three-leg options")
    st.caption("These tickets overlap. Treat them as alternatives. The book sets the combined price and boost eligibility.")
    for ticket in doc["combos"]:
        kind = ticket["kind"]
        with st.container(border=True):
            st.markdown(f'**{kind} · {ticket["title"]}** &nbsp; · &nbsp; {outcomes[kind]}')
            if outcomes[kind] in ("Hit", "Miss") and any(refs[k]["status"] == "VOID" for k in ticket["refs"]):
                st.caption("Official scratch removed · Graded on two remaining legs · No units or ROI")
            for key in ticket["refs"]:
                t, ref = by_id[key], refs[key]
                leg = t["legs"][0]
                status = "" if ref["status"] == "PENDING" else " · " + ref["status"].title()
                if ref["leg_results"] and ref["leg_results"][0].get("actual") is not None:
                    status += f' · Final {ref["leg_results"][0]["actual"]} {_MARKET[leg["market"]]}'
                st.markdown(f'[{_leg(leg)}]({t["source"]}) · **{t["odds"]:+d}** · '
                            f'{t["book"]} · {leg["game"]} · {_time(leg["start_utc"])}{status}')
            st.write(ticket["note"])
    st.subheader("Why these picks")
    for key in doc["top"] + doc["extra"]:
        t = by_id[key]
        leg = t["legs"][0]
        with st.expander(_leg(leg)):
            st.write(t["rationale"])
            a, b, c = t["hits"]
            st.caption(f'{leg["game"]} · {_time(leg["start_utc"])} · {a}/5 · {b}/10 · {c}/20 · '
                       f'[{t["book"]} {t["odds"]:+d}]({t["source"]}) · BE {_pct(refs[key]["be_pct"])}')
    st.caption("Sources include the saved pregame game logs, linked BetSharp prices and "
               "[projected lines and units](https://fantasyteamadvice.com/nhl/starting-lineups).")
