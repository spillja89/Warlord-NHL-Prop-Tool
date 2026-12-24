"""Read-only integrity summary for the saved tracker, before any live overlays."""
from __future__ import annotations

import pandas as pd

from hot_players import display_form_log, games, quotes, windows as form_windows
from pp_pk_windows import columns

PROPS = (("Points", .5), ("Points", 1.5), ("Assists", .5),
         ("Goal", .5), ("SOG", 2.5), ("PPP", .5))


def prop_coverage(entries, rows, team_ok, minutes_ok):
    """Count unique priced player-games. A zero is known, a missing stat is not."""
    positions = {id(row): i for i, row in enumerate(rows)}
    result = []
    for market, line in PROPS:
        stats = dict.fromkeys(("Priced", "Matchup", "PP minutes", "No log",
                               "L5", "L10", "L20", "Short L20", "Missing stats"), 0)
        for q in entries:
            if (q["market"], q["line"]) != (market, line):
                continue
            i = positions[id(q["row"])]
            stats["Priced"] += 1
            stats["Matchup"] += int(team_ok.iloc[i])
            stats["PP minutes"] += int(minutes_ok.iloc[i])
            w = form_windows(display_form_log(q["row"]), market, line, q["Date"])
            if not w:
                stats["No log"] += 1
                continue
            for key in ("L5", "L10", "L20"):
                stats[key] += int(w[key]["complete"])
            if w["L20"]["missing"]:
                stats["Missing stats"] += 1
            elif w["L20"]["games"] < 20:
                stats["Short L20"] += 1
        result.append({"Prop": f"{market} {line}", **stats})
    return result

REQUIRED = (
    "Team_PPO_PG", "Opp_PKO_PG", "Team_PP_Time_PG", "Opp_PK_Time_PG",
    "NHL_Team_Prior_GP", "NHL_Opp_Prior_GP", "Official_Opp_MinutesPG_Season",
    "Official_Opp_PK_L10_Goals_PG", "SOGV3_NHL_Opp_SA_L5_PG",
    "NHL_Opp_SA_10_PG", "AssistV3_Official_Opp_L10_GA_PG",
)


def check(frame):
    """Count input holes separately from conditional move, price and result slots."""
    def col(name):
        return frame[name] if name in frame else pd.Series(index=frame.index, dtype=object)

    # Watchlist newcomers without a season sample intentionally lack model fields.
    watched = col("Roster_Watch").astype(str).str.casefold().isin({"true","1","1.0"})
    expected = ~(watched & col("Model_Stats_Season").eq("Unavailable"))
    good_team = expected.copy()
    missing = {}
    for k in REQUIRED:
        valid = pd.to_numeric(col(k), errors="coerce").between(0, 1000)
        missing[k] = int((expected & ~valid).sum())
        good_team &= valid
    rows = frame.to_dict("records")
    windows = [columns(r) for r in rows]
    for window in ("L5", "L10", "season"):
        field = f"Opp PK {window} %"
        valid = pd.Series([w[field] is not None for w in windows], index=frame.index, dtype=bool)
        missing[field] = int((expected & ~valid).sum())
        good_team &= valid
    bad_dates = pd.Series(False, index=frame.index)
    day = col("Date").astype(str).str[:10]
    slate = pd.to_datetime(day, errors="coerce")
    for side in ("Team", "Opp"):
        last = col(f"NHL_{side}_Latest_source_date")
        dt = pd.to_datetime(last.astype(str).str[:10], errors="coerce")
        bad_dates |= slate.isna() | dt.isna() | dt.ge(slate)
    missing["prior team dates"] = int((expected & bad_dates).sum())
    minutes = pd.to_numeric(col("Official_Player_MinutesPG_Season"), errors="coerce")
    missing["official player PP minutes"] = int((expected & ~minutes.between(0, 60)).sum())

    warnings = []
    # Inspect the source slots too. quotes() intentionally drops broken offers,
    # so a priced-only count would never expose a missing book, odds or line.
    for market in ("Points", "Assists", "Goal", "ATG", "SOG", "PPP"):
        broken = 0
        for suffix in ("", "_1", "_2", "_3", "_4"):
            keys = [f"BDL_{market}_{field}{suffix}" for field in ("Line", "Odds", "Book")]
            if not any(k in frame for k in keys):
                continue
            present = frame.reindex(columns=keys).replace(r"^\s*$", None, regex=True).notna()
            broken += int((present.any(axis=1) & ~present.all(axis=1)).sum())
        if broken:
            warnings.append(f"{market} incomplete book offers · {broken}")
    missing = {k: v for k, v in missing.items() if v}
    if any(f in missing for f in REQUIRED) or "prior team dates" in missing:
        warnings.append("Official team history is incomplete. Some moves could not be evaluated.")
    if any(k.startswith("Opp PK ") for k in missing):
        warnings.append("Some PK windows are unavailable.")
    if "official player PP minutes" in missing:
        warnings.append(f"{missing['official player PP minutes']} rows lack official player PP minutes.")
    if "Game_ID" in frame and "Player_ID" in frame:
        identified = frame.dropna(subset=["Game_ID", "Player_ID"])
        repeats = int(identified.duplicated(["Game_ID", "Player_ID"]).sum())
        if repeats:
            warnings.append(f"{repeats} duplicate player-game rows.")
    entries = quotes(rows)
    props = prop_coverage(entries, rows, good_team & ~bad_dates, minutes.between(0, 60))
    if any(p["Missing stats"] for p in props):
        warnings.append("Some game logs lack individual prop stats in the last 20 games.")
    priced = {q["identity"][:3]: q["row"] for q in entries}
    logs = sum(bool(games(display_form_log(r), str(r.get("Date"))[:10])) for r in priced.values())
    if logs < len(priced):
        warnings.append(f"{len(priced)-logs} priced players lack a usable saved game log.")
    if day.ge("2026-12-19").any():
        feeds = {"skaters", "teams", "goalies", "official"}
        absent = set()
        for sources in col("Forge_Sources").fillna("").unique():
            absent.update(feeds - set(str(sources).split(",")))
        if absent:
            warnings.append("Forge input missing — " + ", ".join(sorted(absent)) + ".")
    return {"rows": len(frame), "expected": int(expected.sum()),
            "team_rows": int((good_team & ~bad_dates).sum()),
            "missing": missing, "warnings": warnings,
            "priced": len(priced), "logs": logs, "props": props}


def validate_capture(frame):
    """Protect the last snapshot if the official team data vanished in a merge.

    A missing quote, no qualifying move, a short log or zero PP opportunities
    in a recent window are all legitimate and do not prevent a capture.
    """
    info = check(frame)
    for message in info["warnings"]:
        print(f"[Integrity] {message}")
    critical = ("NHL_Team_Prior_GP", "NHL_Opp_Prior_GP", "prior team dates",
                "Team_PPO_PG", "Opp_PKO_PG", "Team_PP_Time_PG", "Opp_PK_Time_PG")
    lost = [k for k in critical if info["expected"] and
            info["missing"].get(k) == info["expected"]]
    if lost:
        raise RuntimeError("Official matchup data missing across the slate. "
                           "Previous tracker preserved. Check " + ", ".join(lost))
    return info


def render(st, frame):
    if frame.empty:
        return
    info = check(frame)
    label = (f"Tracker check · {info['team_rows']}/{info['expected']} model rows with team and PK data"
             f" · {info['logs']}/{info['priced']} priced players with game logs")
    if info["warnings"]:
        st.warning(label + ". " + " ".join(info["warnings"]))
        if info["missing"]:
            with st.expander("Missing tracker inputs"):
                st.table([{"Field": key, "Missing rows": n} for key, n in info["missing"].items()])
    else:
        st.caption(label)
    with st.expander("Tracker coverage by prop"):
        st.table(info["props"])
        st.caption("Each priced player and line counts once per game. L5, L10 and L20 count complete windows. Short L20 means fewer than 20 logged games with all available stats known.")
    return info
