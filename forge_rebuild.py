"""First-half research. Isolated pregame tags, with no influence on core picks."""
from datetime import datetime, timezone
from html import escape
import json
from zoneinfo import ZoneInfo

from hot_players import number, player_id, quotes, text
from forge_forward import _VERSION, _quote, read_forward

CT = ZoneInfo("America/Chicago")
START = "2027-01-01"
END = "2027-05-01"
RULES = [
    dict(name="Arc Weaver", market="Assists", line=.5, band=(-200, 140),
         criteria="PP time ≥3.50 min/game · Opponent 5v5 high-danger chances allowed ≥1.50/60",
         study="444/754 · +128.20u · +17.0% ROI",
         test="163/290 · 56.2% hit · 51.5% BE · +24.65u · +8.5% ROI",
         risk="132 games · 48 players. Without Edmonton, the most profitable team, +12.64u."),
    dict(name="Furnace Break", market="PPP", line=.5, band=(200, 400),
         criteria="PP on-ice xG ≥0.40/game · Opposing goalie GAA ≥3.50 over at least 5 games",
         study="95/221 · +115.40u · +52.2% ROI",
         test="33/80 · 41.3% hit · 29.3% BE · +34.50u · +43.1% ROI",
         risk="29 games · 56 players. Without St. Louis and Vancouver as opponents, −3.65u. Unconfirmed goalies went 5/24, −6.25u."),
]
CATALOG = {r["name"]: (r["market"], r["line"]) for r in RULES}


def _time(v):
    try:
        t = datetime.fromisoformat(text(v).replace("Z", "+00:00"))
        return t if t.tzinfo else None
    except (TypeError, ValueError, OverflowError):
        return None


def _eligible(row, day, now):
    check = _time(row.get("Odds_Checked_UTC"))
    start = _time(row.get("StartTimeUTC"))
    return bool(check and start and check <= now < start
                and text(row.get("Date"))[:10] == day == start.astimezone(CT).date().isoformat()
                and player_id(row.get("Player_ID")) and player_id(row.get("Game_ID"))
                and text(row.get("Player"))
                and text(row.get("Team")) != text(row.get("Opp"))
                and {text(row.get("Team")), text(row.get("Opp"))} == set(text(row.get("Game")).split("@"))
                and text(row.get("Odds_Name_Ambiguous")).lower() not in {"1", "1.0", "true", "yes"}
                and text(row.get("Lineup_Status")).lower() != "not dressed")


def matches(row, day, now):
    if not _eligible(row, day, now) or text(row.get("Model_Stats_Season")) != "2026-2027":
        return []
    available = {(q["market"], q["line"]): q for q in quotes([row])}
    tags = []
    for rule in RULES:
        market, line = rule["market"], rule["line"]
        q = available.get((market, line))
        lo, hi = rule["band"]
        if not q or not lo <= q["odds"] <= hi:
            continue
        if market == "Assists":
            hd = number(row.get("opp_5v5_HDCA60"))
            # The tracker can use 50 as a missing-data sentinel.
            if hd is None or hd == 50 or hd < 1.5 - 1e-9 or (number(row.get("PP_TOI_per_game")) or 0) < 3.5 - 1e-9:
                continue
        else:
            check = _time(row.get("Goalie_Check_UTC"))
            if text(row.get("Goalie_Check_UTC")) and (not check or check > now):
                continue
            if ((number(row.get("Opp_GP")) or 0) < 5
                    or (number(row.get("Opp_GAA")) or 0) < 3.5 - 1e-9
                    or (number(row.get("PP_OnIce_xG_per_game")) or 0) < .4 - 1e-9):
                continue
        tags.append([rule["name"], market, line, q["odds"], q["book"]])
    return tags


def capture(frame, day, now=None):
    now = now or datetime.now(timezone.utc)
    if (frame.empty or not now.tzinfo or not START <= day < END
            or day != now.astimezone(CT).date().isoformat()):
        return frame
    tags = [json.dumps(matches(row, day, now), ensure_ascii=False, separators=(",", ":"))
            for row in frame.to_dict("records")]
    return frame.assign(H2_Version=_VERSION, H2_UTC=now.isoformat(), H2_Matches=tags,
                        H2_Goalie_Status=frame.get("Opp_Goalie_Status", "Unknown"))


def _saved(row, day, now):
    stamp = _time(row.get("H2_UTC"))
    if not (stamp and stamp <= now and stamp.astimezone(CT).date().isoformat() == day
            and text(row.get("H2_Version")) == _VERSION and _eligible(row, day, stamp)
            and now < _time(row["StartTimeUTC"])):
        return []
    try:
        tags = json.loads(row["H2_Matches"])
        return [_quote(t, CATALOG) for t in tags] if isinstance(tags, list) else []
    except (ValueError, TypeError, KeyError, RecursionError, OverflowError):
        return []


def _summary(s):
    if not s.get("n"):
        return "No settled matches"
    return (f"{s['hits']}/{s['n']} · {s['hits']/s['n']:.1%} hit · {s['be']:.1%} BE · "
            f"{s['units']:+.2f}u · {s['roi']:+.1%} ROI · {s['players']} players · {s['games']} games")


def render(st, frame, *, market, view, status, fetch, changes=(), now=None):
    now = now or datetime.now(timezone.utc)
    day = now.astimezone(CT).date().isoformat()
    rules = [r for r in RULES if market in (None, r["market"], (r["market"], r["line"]))]
    if view == "Core only" or not rules or day >= END:
        return
    sources = status.get("source_files", {})
    metrics, dates, issues = read_forward(day, RULES, manifest=sources, fetch=fetch)
    slots = {r["name"]: {} for r in rules}
    tagged = False
    for row in frame.to_dict("records") if day >= START else []:
        if text(row.get("Date"))[:10] != day:
            continue
        tagged |= text(row.get("H2_Version")) == _VERSION
        for name, kind, line, price, book in _saved(row, day, now):
            if name not in slots:
                continue
            checked = _time(row["Odds_Checked_UTC"]).astimezone(CT)
            be = 1 / (1 + (price / 100 if price > 0 else -100 / price))
            who = escape(text(row["Player"]))
            game = escape(text(row["Game"]))
            info = f"{checked:%I:%M %p} CT · {be:.1%} BE"
            def value(key, places=2):
                v = number(row.get(key))
                return f"{v:.{places}f}" if v is not None else "—"
            if kind == "PPP":
                goalie = escape(text(row.get("Opp_Goalie")) or "unknown")
                label = escape(text(row.get("H2_Goalie_Status")) or "Unknown")
                info += (f" · PP xG/game {value('PP_OnIce_xG_per_game', 3)}"
                         f" · Saved goalie {goalie} ({label}) · GAA {value('Opp_GAA')}"
                         f" · {value('Opp_GP', 0)} games")
                if text(row.get("Opp")) in changes:
                    info += " · Starter changed. Skip until refreshed."
            else:
                info += (f" · PP min/game {value('PP_TOI_per_game')}"
                         f" · Opp. 5v5 HDCA/60 {value('opp_5v5_HDCA60')}")
            key = player_id(row["Game_ID"]), player_id(row["Player_ID"])
            slots[name][key] = (f'<li><b>{who}</b> · {game} · {price:+g} {escape(book)}'
                                f'<br><small>{info}</small></li>')
    cards = []
    for rule in rules:
        name = rule["name"]
        s = metrics.get(name, {})
        lo, hi = rule["band"]
        rows = "".join(slots[name].values())
        pending = f" · {s['pending']} pending" if s.get("pending") else ""
        lines = f"<ul>{rows}</ul>" if rows else "<p>No saved pregame matches in this view.</p>"
        cards.append(f"""<article><small>OVER 0.5 {rule['market'].upper()} &nbsp; / &nbsp; {lo:+d} to {hi:+d}</small>
        <h3>{name}</h3><p>{rule['criteria']}</p>
        <strong>Forward · {_summary(s)}{pending}</strong>{lines}
        <details><summary>First-half results and concentration</summary>
        <p>Oct 13–Dec 30 · {rule['study']}</p>
        <p>Nov 27–Dec 30 subset · {rule['test']}</p><p>{rule['risk']}</p>
        <p>These are historical tests using one unit per play. Both uncertainty intervals include a loss.</p></details></article>""")
    label = "Forward tracking starts Jan 1 CT. No backfills." if day < START else (
        "Saved pregame matches only." if tagged else "No Jan 1 or later captures loaded for today.")
    if dates:
        label += f" Forward grades loaded from {len(dates)} slates through {dates[-1]}."
    if issues or (day > START and (not sources or status.get("sync_ok") is False)):
        label += " Grade coverage incomplete or unverified."
    st.html("""<style>.h2forge{background:#111c2b;color:#eef4ff;border:1px solid #865737;
    border-top:3px solid #ed994f;border-radius:15px;padding:18px;margin:8px 0 18px}
    .h2forge header{font-size:20px;font-weight:800}.h2forge section{display:grid;
    grid-template-columns:repeat(auto-fit,minmax(min(100%,320px),1fr));gap:14px}
    .h2forge article{background:#19293c;border-radius:10px;padding:15px;font-size:15px}
    .h2forge article h3{padding:5px 0;color:#fff;font-size:22px}.h2forge small,
    .h2forge summary{color:#ffca89}.h2forge summary{cursor:pointer}.h2forge strong{color:#b5e9fb}
    .h2forge p,.h2forge li{font-size:14px;margin:7px 0 12px}.h2forge ul{padding:0 0 0 17px}</style>"""
    + '<div class="h2forge"><header>First-half rebuild · Forward tests</header>'
    + '<p>' + label + ' These trials are separate from core rankings.</p><section>'
    + "".join(cards) + '</section></div>')
