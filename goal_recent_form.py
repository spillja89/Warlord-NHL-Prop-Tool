"""Pregame current-season goal form for the 2026-27 Goal move tree."""

from __future__ import annotations

from collections import defaultdict
from io import BytesIO
from datetime import datetime, timezone
from hashlib import sha256
import json
from zipfile import ZipFile

import pandas as pd


def recent_goals_from_log(raw, slate_date: str):
    try:
        games = json.loads(raw).get("games", [])
        prior = sorted((game for game in games if game.get("d", "") < slate_date),
                       key=lambda game: game["d"])
        return sum(float(game.get("g") or 0) for game in prior[-5:]) / min(5, len(prior)) if prior else None
    except (TypeError, ValueError, AttributeError):
        return None


def recent_goal_form_by_player(session, season_start: int, slate_date: str) -> dict[int, dict[str, float]]:
    """Use only completed regular-season MoneyPuck games before the slate date.

    Missing or invalid source data stays unavailable; no season-average proxy is
    substituted for the five-game xG measure used in the graded move research.
    """
    url = ("https://peter-tanner.com/moneypuck/downloads/"
           f"seasonPlayersSummary/skaters/{season_start}.zip")
    response = session.get(url, timeout=45)
    response.raise_for_status()
    with ZipFile(BytesIO(response.content)) as archive:
        with archive.open(f"{season_start}.csv") as source:
            frame = pd.read_csv(source,
                                usecols=lambda name: name in {"playerId", "gameId", "gameDate", "situation", "I_F_goals", "I_F_xGoals", "OnIce_F_xGoals", "icetime"})
    from individual_xg_windows import from_game_frame as capture_xg_windows
    recent_individual_xg = capture_xg_windows(
        frame, slate_date, season_start,
        source_sha256=sha256(response.content).hexdigest(),
        fetched_utc=datetime.now(timezone.utc).isoformat(),
    )
    from pp_recent_xg import from_game_frame
    recent_pp = from_game_frame(frame, slate_date, season_start)
    frame = frame.loc[frame["situation"].eq("all")].copy()
    frame["gameDate"] = frame["gameDate"].astype(str)
    frame = frame.loc[frame["gameDate"].lt(slate_date.replace("-", ""))]
    for field in ("I_F_goals", "I_F_xGoals"):
        frame[field] = pd.to_numeric(frame[field], errors="coerce")
    frame = frame.dropna(subset=["playerId", "I_F_goals", "I_F_xGoals"])
    grouped = defaultdict(list)
    for player_id, game_date, goals, xg in frame[["playerId", "gameDate", "I_F_goals", "I_F_xGoals"]].itertuples(index=False, name=None):
        grouped[int(player_id)].append((game_date, float(goals), float(xg)))
    result = {player_id: {
                "G": round(sum(game[1] for game in sorted(games)[-5:]) / min(5, len(games)), 4),
                "xG": round(sum(game[2] for game in sorted(games)[-5:]) / min(5, len(games)), 4),
            } for player_id, games in grouped.items()}

    for player_id, values in recent_pp.items():
        result.setdefault(player_id, {}).update(values)
    for player_id, values in recent_individual_xg.items():
        result.setdefault(player_id, {}).update(values)
    return result

