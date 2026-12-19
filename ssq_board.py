"""Independent SSQ page. Only SSQ data is read or rendered here."""
from datetime import datetime, timedelta
from html import escape

import requests
import streamlit as st

from ssq_grading import _utc
from ssq_reports import reports, check_report, evaluate
from ssq_store import ROOT, CT, check_lock, local_locks, local_results, replay

_BASE = "https://raw.githubusercontent.com/spillja89/Warlord-NHL-Prop-Tool/launch/2026-warlord-readiness/ssq"
_MARKET = {"Goal": "goals", "Points": "points", "Assists": "assists",
           "PPP": "power-play points", "SOG": "shots on goal"}


@st.cache_data(ttl=120, show_spinner=False)
def _get(path, bucket):
    r = requests.get(f"{_BASE}/{path}", params={"v": bucket}, timeout=(2, 4))
    if r.status_code == 404 and path.startswith(("locks/", "reports/")):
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
        f'ALL SLATES &nbsp; / &nbsp; {t["bets"]} SETTLED &nbsp; · &nbsp; {t["pending"]} PENDING</div>'
        f'<div style="display:flex;flex-wrap:wrap;gap:16px;margin-top:16px">{tiles}</div></div>',
        unsafe_allow_html=True)
    if t["invalid"]:
        st.warning(f'{t["invalid"]} ticket(s) failed a lock check and are excluded.')
    st.caption("One unit per ticket. Hit rate, average break-even and ROI use settled wins and losses only.")


def _card(t):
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
            st.caption(" · ".join(parts))
        st.write(t["rationale"])
        if state == "INVALID" or "void" in t.get("reason", "").lower():
            st.caption(t["reason"])
        with st.expander("Price and grading details"):
            st.write(f'1u risked · Ticket {t["id"]} · [Price source]({t["source"]})')
            for leg in t["legs"]:
                st.caption(f'{leg["player"]} · Price checked {_time(leg["odds_utc"])} · '
                           f'[NHL game](https://www.nhl.com/gamecenter/{leg["game_id"]})')
            if t["category"] == "Parlay":
                st.caption("Graded once at the quoted price for the whole parlay.")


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
    slate, report, record = st.tabs(["Picks by date", "Top props & parlays", "Results and history"])
    with slate:
        today = now.date().isoformat()
        days = sorted({today, *(t["date"] for t in tickets)}, reverse=True)
        day = st.selectbox("Slate", days, key="ssq_day",
                           format_func=lambda d: ("Today · " if d == today else "") + d)
        group = [t for t in tickets if t["date"] == day]
        if not group:
            st.info("No SSQ picks locked for this slate. A day with no picks adds no bets or losses.")
        for t in group:
            _card(t)
    with report:
        try:
            _reports(now, saved)
        except (KeyError, ValueError, OSError, TypeError, IndexError):
            st.warning("The latest SSQ write-up could not be verified. The paper record is separate.")
    with record:
        st.subheader("Performance by ticket type")
        st.dataframe([{"Type": t["category"], "W–L": f'{t["wins"]}–{t["losses"]}',
                       "Hit rate": _pct(t["hit_pct"]), "Avg. BE": _pct(t["be_pct"]),
                       "Net": _net(t), "ROI": _pct(t["roi_pct"]), "Pending": t["pending"],
                       "Void": t["void"], "Invalid": t["invalid"]} for t in totals],
                     hide_index=True, width="stretch")
        if tickets:
            st.subheader("All locked tickets")
            st.dataframe([{"Date": t["date"], "Type": t["category"],
                           "Pick": " + ".join(map(_leg, t["legs"])), "Book": t["book"],
                           "Odds": f'{t["odds"]:+d}', "BE": _pct(t["be_pct"]),
                           "Status": t["status"].title(), "Net": _net(t)} for t in tickets],
                         hide_index=True, width="stretch")
    st.caption("Paper record only. Morning grading uses official NHL scores and scoring credits. "
               "Unresolved players remain pending. A parlay counts as one ticket. "
               "SSQ records stay separate from Warlord, Played and Tail.")


def _reports(now, saved):
    docs = reports()
    for day, entry in saved.items():
        docs.setdefault(day, entry["lock"])
    today = now.date().isoformat()
    if today not in docs:
        try:
            fresh = _get(f"reports/{today}.json", int(now.timestamp()) // 120)
            if fresh:
                docs[today] = check_report(fresh, today)
        except requests.RequestException:
            st.caption("Couldn’t check for a new report. Showing saved reports only.")
    if not docs:
        st.info("No pregame reports yet.")
        return
    day = st.selectbox("Pregame report", sorted(docs, reverse=True), key="ssq_report_date")
    doc = docs[day]
    refs, outcomes = evaluate(doc, saved.get(day))
    by_id = {t["id"]: t for t in doc["tickets"]}
    st.caption(f'Frozen {_time(doc["locked_utc"])} · Standalone prices checked pregame · '
               'Combo outcomes are tracked separately. Only priced tickets in Picks by date count toward ROI.')
    path = ROOT / "reports" / f"{day}.html"
    if path.is_file():
        st.download_button("Download the full pregame report", path.read_bytes(),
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
            for key in ticket["refs"]:
                t, ref = by_id[key], refs[key]
                leg = t["legs"][0]
                status = "" if ref["status"] == "PENDING" else " · " + ref["status"].title()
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
