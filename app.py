import os
import glob
import math
import re
import hmac
import json
import uuid
from html import escape
from pathlib import Path
from datetime import datetime, date, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st
from matchup_display import matchup_label, start_time_text, with_matchup_times
from battle_roster import render_battle_roster
from slate_browsing import BOARD_ORDERS, frame_slots, slot_options, start_stamp, sort_cards, sort_rows

from published_output import fetch_grade_file, fetch_tracker, is_newer_tracker, list_grade_files, local_matches_sha, save_if_changed
from warlord_moves_2026 import VERSION as MOVE_KIT_VERSION
from sog_moves_current import is_current_sog25, sog_base_eligible
from sog_profiles_2026 import active_moves as active_sog_moves
from sog_confidence import sog_confidence_color, sog_confidence_style
from points_moves_current import attach_points_moves, VERSION as POINTS_CURRENT_VERSION
from sog_matrix import VERSION as SOG_MATRIX_VERSION
from warlord_moves_2026 import best_move, points_moves, sog_moves, assists_moves as _assists_mapped_moves
from goal_moves_current import goal_profile_score
from goal_routes_v4 import profile_values as goal_v2_values, LABELS as GOAL_V3_LABELS
from goal_card_routes import card_moves as _goals_carry_moves, summary as goal_move_summary, move_rank as _goal_family_rank
from warlords_night_board import CLASSES, baseline_audit, rank_warlords, rank_priced_slate, featured_warlords, unfeatured_baselines, goal_display_cards, render_warlords, render_power_play_form, render_power_play_quotes_table, _character_uri
from pp_card_context import attach_pp_card_context, VERSION as PP_CARD_CONTEXT_VERSION
from player_form import compact_regular_log, summarize_form
from current_season_stats import current_season_rows, season_for_day
from season_sources import (fetch_moneypuck_skaters, fetch_moneypuck_teams,
                            fetch_nhl_player_log, fetch_nhl_skaters,
                            league_season_rows, power_play_team_ranks,
                            slate_team_matchup_rows, team_season_rows)
from ledger_store import append_bet as _append_cloud_bet, recent_bets as _recent_cloud_bets
from played_cards import render_markable_boards, render_markable_pp_table, render_pick_list
from power_play_quotes import (fetch_current_pp_usage, format_pk_minutes_per_game,
                               format_ppp_book_prices,
                               opponent_pk_seconds_per_opportunity,
                               priced_ppp_quotes, team_pp_goal_research_flag,
                               team_pp_goal_research_label, team_pp_goal_research_tier,
                               team_pp_goal_research_signals,
                               team_pp_goal_research_compact)
from player_availability import apply_live_injury_overlay, unavailable_mask
from position_sog import current_slate_only, fetch_position_sog, position_matchup, SOURCE_URL as POSITION_SOG_URL
from typesafe_shadow import (review as _jev_review, review_flagged_cards as _jev_batch_review,
                             review_source_difference as _jev_source_review)
from blade_check import check_slate as _check_blade
from source_reconcile import compare_slate_sources as _compare_slate_sources
from points15_research import context as _points15_research_context, summarize as _summarize_points15_research


@st.cache_data(ttl=600, show_spinner=False)
def _cached_display_pk_context(slate_day, teams):
    from pp_gamecenter_recovery import gamecenter_context
    return gamecenter_context(slate_day, teams)


@st.cache_data(ttl=600, show_spinner=False)
def _cached_current_pp_usage(season_id: int, before_date: str, report_version: str = "complete-pages-v1"):
    return fetch_current_pp_usage(season_id, before_date)


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_league_skaters(season_id: int):
    return fetch_nhl_skaters(season_id)


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_moneypuck_skaters(start_year: int):
    return fetch_moneypuck_skaters(start_year)


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_moneypuck_teams(start_year: int):
    return fetch_moneypuck_teams(start_year)


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_player_log(player_id: int, season_id: int):
    return fetch_nhl_player_log(player_id, season_id)


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_position_sog(season: str):
    try:
        return fetch_position_sog(season), None
    except Exception as exc:
        return None, type(exc).__name__


def _position_sog_for_day(slate_day: str):
    today = datetime.now(ZoneInfo("America/Chicago")).date()
    if not current_slate_only(slate_day, today):
        return None, None
    return _cached_position_sog(season_for_day(slate_day))


def _add_position_sog_to_cards(cards: list[dict], data: dict | None) -> None:
    for card in cards:
        card["position_sog"] = position_matchup(
            card.get("team"), card.get("game"), card.get("position"), data)
# -------------------------
# Back-compat SVG helpers (used by player-card tags / older HUD snippets)
# -------------------------
if "_svg_get" not in globals():
    def _svg_get(fname: str) -> str:
        """Return raw SVG markup from assets/icons/<fname>."""
        try:
            return _load_svg_icon(fname)
        except Exception:
            return ""

if "_svg_inline" not in globals():
    def _svg_inline(svg: str, size: int = 20, title: str = "") -> str:
        """Wrap raw SVG markup in a span for inline rendering (safe, non-breaking)."""
        try:
            if not svg:
                return ""
            ttl = (title or "").replace('"', "&quot;")
            # keep sizing stable; global CSS clamps icon size to prevent 'giant icon' rerun bug
            return f'<span class="wl-ico wl-mono" title="{ttl}">{svg}</span>'
        except Exception:
            return ""



def render_odds_implied_reference(location="main", title="Odds → Implied% (break-even)"):
    """Simple reference block: American odds (+odds ladder) → implied break-even probability.

    location: "main" (st) or "sidebar" (st.sidebar)
    """
    try:
        import streamlit as st
    except Exception:
        return

    host = st if location == "main" else st.sidebar

    odds_list = [100,110,120,130,140,150,160,170,180,190,200,210,220,230]

    # Build a compact markdown table (no pandas)
    lines = []
    lines.append("| Odds | Implied% |")
    lines.append("|---:|---:|")
    for o in odds_list:
        try:
            imp = implied_prob_from_american(float(o)) * 100.0
        except Exception:
            imp = 100.0 / (float(o) + 100.0) * 100.0
        lines.append(f"| +{int(o)} | {imp:.2f}% |")

    with host.expander(title, expanded=False):
        host.caption(
            "Implied% shown is the break-even rate from the listed odds (not true two-sided no-vig). "
            "Use this to compare: Edge = Our Hit% − Implied%."
        )
        host.markdown("\n".join(lines))


# --- GLOBAL ICON CSS (always inject; prevents oversized SVGs on reruns) ---
st.markdown("""
<style>
/* All inline SVG icons injected via _svg_icon() */
.wl-ico { display:inline-flex; align-items:center; justify-content:center; line-height:0; overflow:hidden; }
.wl-ico svg { width:20px !important; height:20px !important; max-width:20px !important; max-height:20px !important; }


      /* -------------------------
               VENGEANCE BANNER
               ------------------------- */
            .vengeance-wrap{
              color: rgba(255,255,255,0.96);
              text-shadow: 0 1px 2px rgba(0,0,0,0.55);
              border-radius: 18px;
              padding: 14px 16px;
              border: 1px solid rgba(255,255,255,0.12);
              box-shadow: 0 8px 22px rgba(0,0,0,0.28);
              margin: 10px 0 14px 0;
            }
            .vengeance-pre{
              background: radial-gradient(1200px 120px at 10% 0%, rgba(255,255,255,0.14), rgba(0,0,0,0.0)),
                          linear-gradient(90deg, rgba(25,25,25,0.95), rgba(45,18,18,0.92));
            }
            .vengeance-live{
              background: radial-gradient(900px 140px at 15% 0%, rgba(255,255,255,0.16), rgba(0,0,0,0.0)),
                          linear-gradient(90deg, rgba(80,0,0,0.95), rgba(20,10,10,0.92));
              animation: vengeancePulse 1.6s ease-in-out infinite;
            }
            .vengeance-post{
              background: radial-gradient(1200px 120px at 10% 0%, rgba(255,255,255,0.10), rgba(0,0,0,0.0)),
                          linear-gradient(90deg, rgba(20,25,32,0.95), rgba(12,18,20,0.92));
            }
            @keyframes vengeancePulse{
              0%{ filter: brightness(1.00); transform: translateY(0px); }
              50%{ filter: brightness(1.08); transform: translateY(-1px); }
              100%{ filter: brightness(1.00); transform: translateY(0px); }
            }
            .vengeance-kicker{
              color: rgba(255,255,255,0.78);
              font-weight: 900;
              letter-spacing: 1.2px;
              font-size: 12px;
              opacity: 0.9;
              text-transform: uppercase;
            }
            .vengeance-head{
              color: rgba(255,255,255,0.98);
              font-weight: 950;
              letter-spacing: 0.6px;
              font-size: 26px;
              line-height: 1.05;
              margin-top: 2px;
            }
            .vengeance-sub{
              color: rgba(255,255,255,0.86);
              margin-top: 4px;
              font-size: 13px;
              opacity: 0.92;
            }
            .vengeance-timer{
              color: rgba(255,255,255,0.96);
              font-weight: 950;
              font-variant-numeric: tabular-nums;
              letter-spacing: 1px;
              font-size: 30px;
              text-align: right;
              line-height: 1.05;
            }
            .vengeance-pill{
              display: inline-block;
              padding: 3px 10px;
              border-radius: 999px;
              border: 1px solid rgba(255,255,255,0.18);
              font-size: 12px;
              font-weight: 800;
              opacity: 0.95;
            }
      
          
</style>
""", unsafe_allow_html=True)
# --- END GLOBAL ICON CSS ---

def _safe_float(v, default=None):
    """Safely convert value to float. Returns default (None if not set) on failure."""
    try:
        if v is None:
            return default
        if isinstance(v, str) and not v.strip():
            return default
        x = float(v)
        if not math.isfinite(x):
            return default
        return x
    except Exception:
        return default





# -------------------------------------------------------------------
# Safety: ensure rich "Why it fires" renderer exists (prevents NameError
# if a partial merge / paste removed the function definition).
# -------------------------------------------------------------------
if "_render_why_it_fires_rich" not in globals():
    def _render_why_it_fires_rich(mkt: str, r, tags: str = "") -> None:
        """Fallback renderer: keeps the app running if rich renderer is missing."""
        mk = str(mkt or "").strip().upper()
        st.caption(f"{mk} — Why it fires")
        if tags:
            st.write(tags)
        # best-effort: print a few key fields
        try:
            for k in ("Player","Game","Pos","Conf_Goal","Conf_Points","Conf_SOG","Conf_Assists",
                      "Matrix_Goal","Matrix_Points","Matrix_SOG","Matrix_Assists",
                      "Goal_Line","Goal_Line","SOG_Line","Points_Line","Assists_Line",
                      "Avg5_SOG","Med10_SOG","ShotIntent","ShotIntent_Pct","opp_5v5_xGA60","Goalie_Weak"):
                if k in getattr(r, "keys", lambda: [])():
                    v = r.get(k, None)
                    if v not in (None, "", np.nan):
                        st.caption(f"{k}: {v}")
        except Exception:
            pass




# =========================
# Ledger helpers (append-only bet tracking)
# =========================
UNIT_VALUE_USD = 50.0   # 1u = $50 (user-defined)
MAX_STAKE_U = 3.0       # cap per play

# CSV headers (append-only)
BETSLIP_HEADERS = [
    'bet_id','date','datetime_placed','game','player','market','line','odds_taken','book','stake_u',
    'earned_green','ev_flag','lock_flag','conf','matrix','model_pct','imp_pct','ev_pct','tier','proof_count','why_tags',
    'opp','opp_goalie','notes'
]

BET_EVENTS_HEADERS = [
    'bet_id','event_type','event_datetime','event_period','event_game_minute','units_net','source','event_notes'
]


def _ledger_paths(output_dir: str) -> tuple[str, str, str]:
    ledger_dir = os.path.join(output_dir, "ledger")
    return ledger_dir, os.path.join(ledger_dir, "betslip.csv"), os.path.join(ledger_dir, "bet_events.csv")


def _ensure_dir(path: str) -> None:
    try:
        os.makedirs(path, exist_ok=True)
    except Exception:
        pass


def american_to_decimal(odds: float) -> float:
    try:
        o = float(odds)
    except Exception:
        return 1.0
    if o == 0:
        return 1.0
    if o > 0:
        return 1.0 + (o / 100.0)
    return 1.0 + (100.0 / abs(o))


def implied_prob_from_american(odds: float) -> float:
    try:
        o = float(odds)
    except Exception:
        return 0.5
    if o == 0:
        return 0.5
    if o > 0:
        return 100.0 / (o + 100.0)
    return abs(o) / (abs(o) + 100.0)


def calc_ev_pct_and_kelly(model_prob: float, odds: float) -> tuple[float, float, float, float]:
    # returns: (imp_prob, ev_pct, kelly_full, dec_odds)
    p = max(0.0001, min(0.9999, float(model_prob)))
    dec = american_to_decimal(float(odds))
    imp = implied_prob_from_american(float(odds))
    b = dec - 1.0
    q = 1.0 - p
    ev_per_dollar = (p * b) - q
    ev_pct = ev_per_dollar * 100.0
    kelly = max(0.0, (b * p - q) / b) if b > 0 else 0.0
    return imp, ev_pct, kelly, dec


def calc_ev_per_dollar(model_prob: float, odds_american: float) -> float | None:
    """Return expected profit (or loss) per $1 staked. Positive = +EV."""
    try:
        p = float(model_prob)
        if p > 1.0:  # accept percent inputs
            p = p / 100.0
        odds = float(odds_american)
        if p <= 0 or p >= 1:
            return None
        if odds == 0:
            return None
        if odds > 0:
            profit_if_win = odds / 100.0
        else:
            profit_if_win = 100.0 / abs(odds)
        ev_per_dollar = p * profit_if_win - (1.0 - p) * 1.0
        return ev_per_dollar
    except Exception:
        return None

def _append_csv_row(path: str, row: dict, headers: list[str]) -> None:
    _ensure_dir(os.path.dirname(path))
    file_exists = os.path.exists(path)
    # ensure all headers exist
    safe_row = {h: row.get(h, "") for h in headers}
    df1 = pd.DataFrame([safe_row], columns=headers)
    if not file_exists:
        df1.to_csv(path, index=False)
    else:
        df1.to_csv(path, mode='a', header=False, index=False)


def _slug(s: str) -> str:
    s = str(s or '').strip()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^A-Za-z0-9_\-\.]", "", s)
    return s


def make_bet_id(date_str: str, player: str, market: str, line: float, odds_taken: float) -> str:
    d = str(date_str or '').replace('-', '')
    return f"{d}_{_slug(player)}_{_slug(market)}_{_slug(line)}_{_slug(int(odds_taken) if float(odds_taken).is_integer() else odds_taken)}_{uuid.uuid4().hex[:12]}"

def render_market_filter_bar(default_min_conf: int = 60, key_prefix: str = "m"):
    c1, c2, c3, c4 = st.columns([1.1, 1.2, 1.1, 1.6])
    with c1:
        greens_only = st.toggle("🟢 Greens", value=False, key=f"{key_prefix}_greens")
    with c2:
        plays_first = st.toggle("⭐ Plays first", value=True, key=f"{key_prefix}_playsfirst")
    with c3:
        hide_reds = st.toggle("Hide 🔴", value=True, key=f"{key_prefix}_hidered")
    with c4:
        min_conf = st.slider("Min Conf", 0, 100, int(default_min_conf), 1, key=f"{key_prefix}_minconf")
    return {
        "greens_only": greens_only,
        "ev_only": False,
        "locks_only": False,
        "plays_first": plays_first,
        "hide_reds": hide_reds,
        "min_conf": min_conf,
    }
def legend_signals():
    with st.expander("Legend (signals)", expanded=False):
        st.markdown(
            '''
<div class="wl-card">
  <div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;">
    <span class="wl-pill wl-green">🟢 Earned Green</span>
    <span class="wl-pill wl-gold">💰 +EV</span>
    <span class="wl-pill wl-purple">🔒 LOCK</span>
    <span class="wl-pill wl-blue">EV_Signal = best EV% shown</span>
  </div>
  <div style="opacity:0.85;font-size:13px;margin-top:8px;">
    Use <b>🟢</b> when the play is earned by proofs, <b>💰</b> when price is +EV, and <b>🔒</b> when both align.
  </div>
</div>
            ''',
            unsafe_allow_html=True,
        )


def _why_sections_header(mkt: str = ""):
    """Presentation-only ledger for MAIN / SUPPORT / TONIGHT (no gates/logic)."""
    return  # Legend hidden (Combat HUD replaces it)
    mk = str(mkt or "").strip().upper()
    # Market color matching (same palette used by pills)
    if "ASSIST" in mk:
        bg = "rgba(168,85,247,0.14)"
        border = "#a855f7"
    elif "SOG" in mk or "SHOT" in mk:
        bg = "rgba(34,197,94,0.14)"
        border = "#22c55e"
    elif "GOAL" in mk or "ATG" in mk:
        bg = "rgba(239,68,68,0.14)"
        border = "#ef4444"
    else:  # POINTS default
        bg = "rgba(59,130,246,0.14)"
        border = "#3b82f6"

    st.markdown(
        f"""
        <div style="padding:12px 14px;border-radius:14px;border:1px solid rgba(0,0,0,0.10);background:{bg};border-left:6px solid {border};margin-bottom:10px;">
          <div style="font-size:18px;font-weight:900;color:#000;margin-bottom:6px;">Why it fires — legend</div>
          <div style="font-size:14px;font-weight:800;color:#000;line-height:1.45;">
            <b>MAIN</b>: primary trigger(s) for this market<br/>
            <b>SUPPORT</b>: independent proofs backing the MAIN trigger (X / 5)<br/>
            <b>TONIGHT</b>: matchup context (goalie / defense / PP env / pace)
          </div>
          <div style="margin-top:10px;font-size:13px;font-weight:800;color:#000;">SUPPORT proofs (max 5)</div>
          <ul style="margin:6px 0 0 18px;padding:0;font-size:13px;line-height:1.35;color:#000;">
            <li><b>Regression pressure</b> (HOT / DUE / OVERDUE, gap)</li>
            <li><b>PP role / distributor</b> (PP1 share, involvement)</li>
            <li><b>Talent tier</b> (STAR / ELITE)</li>
            <li><b>Volume / involvement</b> (TOI, touches/attempts/usage)</li>
            <li><b>Linemate / stack quality</b> (line context helps conversion)</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )



def render_jackpot_meter_ui(reg_gap: float, reg_threshold: float, tier_clean: str) -> None:
    """🎰 Jackpot Meter (UI only).
    Jackpot reflects how strongly current conditions favor regression resolution.
    Talent (ELITE) increases confidence only when regression is already valid.

    NOTE: presentation-only — no gates, no EV logic.
    """
    try:
        rg = float(reg_gap)
    except Exception:
        rg = 0.0
    try:
        thr = float(reg_threshold)
    except Exception:
        thr = 0.0

    reg_valid = (thr > 0) and (rg >= thr)
    tier_u = str(tier_clean or "").strip().upper()
    elite_active = reg_valid and (tier_u == "ELITE")

    # normalize 0-100 for display
    pct = 0.0
    if thr > 0:
        pct = max(0.0, min(100.0, (rg / thr) * 100.0))

    bar_color = "#f5c542" if reg_valid else "#9ca3af"
    glow = "box-shadow: 0 0 14px rgba(245,197,66,0.85);" if elite_active else ""

    st.markdown(
        f"""
        <div class="wl-card" style="margin-top:8px;">
          <div style="display:flex;align-items:center;justify-content:space-between;">
            <div style="font-size:18px;font-weight:900;">🎰 Jackpot Meter</div>
            <div style="font-size:13px;font-weight:800;opacity:0.85;">
              Reg_Gap {rg:.2f} / {thr:.2f}
            </div>
          </div>

          <div style="margin-top:8px;background:#111;border-radius:10px;overflow:hidden;">
            <div style="width:{pct:.0f}%;height:14px;background:{bar_color};{glow}transition:width 0.35s ease;"></div>
          </div>

          <div style="margin-top:8px;font-size:13px;line-height:1.35;">
            <b>Jackpot reflects how strongly current conditions favor regression resolution.</b><br/>
            <span style="opacity:0.85;">
              Talent (ELITE) increases confidence only when regression is already valid.
            </span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _trend_badge_score(mkt: str, d10, d20, d40):
    """
    Presentation-only: derive a compact Window Signal from L10/L20/L40 diffs vs line.

    Returns (badge, score_int_0_100, trend_word).
      - badge: STABLE / DUE / HEATER / VOLATILE / DECLINE / NEUTRAL
      - trend_word: HEATING / COOLING / FLAT

    NOTE (accuracy-first):
      - Treat NaN/blank as missing (do NOT silently coerce to 0).
      - If any of the three diffs are missing, return ("", 0, "") so the UI doesn't lie.
    """
    mk = str(mkt or "").upper().strip()

    # market epsilon: "material" diff threshold (per game)
    eps_map = {"POINTS": 0.15, "ASSISTS": 0.12, "SOG": 0.30, "SHOTS": 0.30}
    eps = float(eps_map.get(mk, 0.20))

    def _num_or_none(v):
        try:
            if v is None:
                return None
            if isinstance(v, str) and not v.strip():
                return None
            x = float(v)
            if math.isnan(x):
                return None
            return x
        except Exception:
            return None

    d10 = _num_or_none(d10)
    d20 = _num_or_none(d20)
    d40 = _num_or_none(d40)
    if d10 is None or d20 is None or d40 is None:
        return "", 0, ""

    def _sgn(x: float) -> int:
        if x > eps:
            return 1
        if x < -eps:
            return -1
        return 0

    s10, s20, s40 = _sgn(d10), _sgn(d20), _sgn(d40)

    # dispersion / stability: how much the window diffs move around
    disp = max(abs(d10 - d20), abs(d20 - d40))

    # score: 100 when windows align tightly; penalize sign flips and dispersion
    # scale dispersion by eps so the score feels comparable per market
    score = 100.0 - 25.0 * (disp / eps) if eps > 0 else 50.0
    if (s10 != s20) or (s20 != s40):
        score -= 15.0
    score = max(0.0, min(100.0, score))
    score_i = int(round(score))

    # trend vs baseline (L10 compared to L40)
    if (d10 - d40) > eps:
        trend = "HEATING"
    elif (d10 - d40) < -eps:
        trend = "COOLING"
    else:
        trend = "FLAT"

    # badge classification (tight + readable)
    if (d10 < -eps) and (d20 < -eps) and (d40 >= 0.0):
        badge = "DUE"
    elif (d10 > eps) and (d20 > eps) and (d40 < 0.0):
        badge = "HEATER"
    elif (d10 >= 0.0) and (d20 >= 0.0) and (d40 >= 0.0) and (disp <= 2.0 * eps):
        badge = "STABLE"
    elif (d40 < -eps) and (d10 < -eps):
        badge = "DECLINE"
    elif (s10 != s20) or (s20 != s40) or (disp > 3.0 * eps):
        badge = "VOLATILE"
    else:
        badge = "NEUTRAL"

    return badge, score_i, trend





# =========================
# SVG Icon system (assets/icons/*.svg)
# =========================
@st.cache_data(show_spinner=False)
def _load_svg_icon(fname: str) -> str:
    """Load an SVG and return raw markup for inline embedding.

    Search order (first hit wins):
      1) <app_dir>/assets/icons/<fname>
      2) <cwd>/assets/icons/<fname>
      3) <app_dir>/<fname>
      4) <cwd>/<fname>

    This makes local dev resilient when icons aren't placed in assets/ yet.
    """
    try:
        app_dir = Path(__file__).parent
    except Exception:
        app_dir = Path.cwd()

    candidates = [
        app_dir / "assets" / "icons" / fname,
        Path.cwd() / "assets" / "icons" / fname,
        app_dir / fname,
        Path.cwd() / fname,
    ]
    p = next((c for c in candidates if c.exists()), None)
    if p is None:
        return ""

    svg = p.read_text(encoding="utf-8", errors="ignore")

    # Strip XML/doctype noise for safer embedding
    svg = re.sub(r"<\?xml[^>]*>", "", svg, flags=re.I).strip()
    svg = re.sub(r"<!DOCTYPE[^>]*>", "", svg, flags=re.I).strip()

    # Strip explicit width/height on root <svg> so CSS always controls sizing
    svg = re.sub(r'(<svg\b[^>]*?)\swidth="[^"]*"', r'\1', svg, flags=re.I)
    svg = re.sub(r'(<svg\b[^>]*?)\sheight="[^"]*"', r'\1', svg, flags=re.I)

    # Remove width/height inside inline style on the <svg ...> tag
    svg = re.sub(r'(<svg\b[^>]*?\sstyle="[^"]*?)\bwidth\s*:\s*[^;"]+;?', r'\1', svg, flags=re.I)
    svg = re.sub(r'(<svg\b[^>]*?\sstyle="[^"]*?)\bheight\s*:\s*[^;"]+;?', r'\1', svg, flags=re.I)

    return svg.strip()


    return svg

def _svg_icon(fname: str, title: str = "", market_cls: str = "wl-goals") -> str:
    """Return inline SVG wrapped in a span. market_cls controls color via CSS."""
    svg = _load_svg_icon(fname)
    if not svg:
        return ""
    ttl = (title or "").replace('"', "&quot;")
    return f'<span class="wl-ico wl-mono {market_cls}" title="{ttl}">{svg}</span>'

def render_valhalla_gate(mkt: str) -> None:
    """Show the same market entry rules used by the frozen move kit."""
    mk = str(mkt or "").strip().upper()
    role = _role_for_market(mk)
    baseline = _CLASS_RULES.get(mk, {}).get("entry", "See the active move conditions below.")

    market_cls = role.get("cls", "wl-neutral")
    icon_html = _svg_icon("valhalla.svg", "Valhalla Gate", market_cls)

    st.markdown(
        f"""
        <div class="wl-gate-card">
            <div class="wl-gate-header">
                <div class="wl-gate-icon">{icon_html}</div>
                <div class="wl-gate-title">
                    THE WARLORD’S GATE TO VALHALLA — {mk}
                </div>
            </div>
            <div class="wl-gate-baseline">
                <b>Entry requires:</b> {baseline}
            </div>
            <div class="wl-gate-note">
                These are move entry conditions. Each named attack needs its own listed stats.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================
# Role system (Carry / Support / Tank / Jungle)
# =========================
_ROLE_INFO = {
    "GOALS":   {"role": "Carry",   "svg": "role_carry.svg",   "cls": "wl-goals",   "emoji": "⚔️"},
    "ASSISTS": {"role": "Support", "svg": "role_support.svg", "cls": "wl-assists", "emoji": "🪄"},
    "POINTS":  {"role": "Tank",    "svg": "role_tank.svg",    "cls": "wl-points",  "emoji": "🛡️"},
    "SOG":     {"role": "Jungle",  "svg": "role_jungle.svg",  "cls": "wl-sog",     "emoji": "🌿"},
}

# One description is reused by the prop headers, move gate, and Ledger.
# Fired counts always come from warlord_moves_2026, never from this copy.
_CLASS_RULES = {
    "GOALS": {"role": "Carry", "market": "Goal", "entry": "Matrix_Goal Green · Goal 0.5", "note": "Goals Moves V2: Green + Goal0.5 + L5 individualxG>=0.52 + L5actualTOI>=18.8; one of six player families must fire. No confidence gate. Optional buffs retain exact player-parent records; V1 stays archived in Inspect."},
    "ASSISTS": {"role": "Support", "market": "Assists", "entry": "Existing moves: Conf ≥81 · assist rank ≥95. New routes: Conf ≥80 · assist rank ≥94. Both require Green · Assists 0.5.", "note": "Existing moves remain active. New facilitator, PP and shot-share routes have separate records and enhanced levels. The new Crit requires both player routes plus team PP actual GF/60 ≥5.7 and opponent 5v5 HDCA/60 ≤2.2."},
    "POINTS": {"role": "Tank", "market": "Points", "entry": "Matrix_Points Green · current-season 0.5 kit at confidence77; 1.5 approved profiles at77/82 by route", "note": "The 0.5 and 1.5 lines have separate move trees."},
    "SOG": {"role": "Jungle", "market": "SOG", "entry": "SOG2.5 · Green · confidence ≥67 base · ≥71 stronger · opponent PK ≤104s/opportunity buff", "note": "Berserker Swipe → Berserker’s Rage. Paralysis adds the PK-duration buff; both upgrades unlock Assassin’s Overdrive. Current-season records: October13–November3. Green retains the original profile/Elite paths and adds remaining shot checks with iXG ≥60. Existing3.5 rules retain their original inputs."},
}


def _class_slate_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Use one dated slate for class counts, even if an upload spans many dates."""
    if "Date" in frame.columns:
        dates = pd.to_datetime(frame["Date"], errors="coerce").dt.date
        if dates.notna().any():
            latest = dates.max()
            return frame.loc[dates.eq(latest)], latest.isoformat()
    return frame, "FILTERED VIEW"


def _slate_start_times(frame: pd.DataFrame) -> dict[str, pd.Timestamp]:
    """One UTC start per game; invalid or unknown starts sort last."""
    if "Game" not in frame.columns:
        return {}
    starts = [start_stamp(row.get("StartTimeUTC"), row.get("StartTimeLocal"))
              for row in frame.to_dict("records")]
    return {str(game): start for game, start in zip(frame["Game"], starts)
            if pd.notna(start) and str(game).strip()}


def _sort_slate_rows(frame: pd.DataFrame, order: str,
                     starts_by_game: dict[str, pd.Timestamp] | None = None) -> pd.DataFrame:
    odds_field = {"Points":"Points_Odds_Over", "Assists":"Assists_Odds_Over",
                  "SOG":"SOG_Odds_Over", "GOALS (0.5)":"Goal_Odds_Over",
                  "Power Play":"BDL_PPP_Odds"}.get(globals().get("page"))
    return sort_rows(frame, order, starts_by_game, odds_field=odds_field)


def _sort_slate_cards(cards: list[dict], order: str,
                      starts_by_game: dict[str, pd.Timestamp]) -> list[dict]:
    return sort_cards(cards, order, starts_by_game)


def _sort_slate_boards(boards: dict[str, list[dict]], order: str,
                       starts_by_game: dict[str, pd.Timestamp]) -> dict[str, list[dict]]:
    return {role: _sort_slate_cards(cards, order, starts_by_game)
            for role, cards in boards.items()}


def _render_class_header(mkt: str, frame: pd.DataFrame) -> None:
    """Prop-page hero with live slate counts from the actual fired move rules."""
    mk = mkt.upper()
    spec = _CLASS_RULES[mk]
    role = spec["role"]
    slate_frame, slate_label = _class_slate_frame(frame)
    cards = rank_priced_slate(slate_frame)[role]
    moves = sum(card["move_count"] for card in cards)
    order_label = ("Posted lines ranked by current model confidence" if slate_sort == "Top ranked"
                   else f"Posted lines sorted by {slate_sort.lower()}")
    from warlords_night_board import _class_roster_art
    art = _class_roster_art(role)
    st.html(f"""<style>
      .wl-prop-hero{{position:relative;isolation:isolate;overflow:hidden;min-height:150px;padding:22px 230px 20px 24px;
        border:1px solid #334761;border-radius:16px;background:linear-gradient(110deg,#111b2b,#243149);color:#f8fafc}}
      .wl-prop-hero img{{position:absolute;z-index:-1;right:12px;top:0;height:245px;opacity:.42;
        mask-image:linear-gradient(90deg,transparent,#000 35%)}}
      .wl-prop-kicker{{font-size:11px;letter-spacing:.18em;color:#cbd5e1;font-weight:800}}
      .wl-prop-hero h2{{font-size:31px;line-height:1.1;margin:6px 0;color:#fff}}
      .wl-prop-hero p{{margin:8px 0;color:#dce5f2;font-size:14px}}
      .wl-prop-meta{{font-size:12px;color:#a9c7ec;font-weight:800;letter-spacing:.04em}}
      .wl-prop-hero--roster{{padding-right:400px;min-height:172px}}
      .wl-prop-hero--roster .wn-support-roster{{position:absolute;z-index:-1;right:0;top:0;height:100%;width:380px;display:flex;opacity:.8;pointer-events:none;mask-image:linear-gradient(90deg,transparent,#000 16%)}}
      .wl-prop-hero--roster .wn-support-roster img{{position:static;width:33.333%;height:100%;object-fit:cover;object-position:center 18%;opacity:1;mask-image:none}}
      @media(max-width:650px){{.wl-prop-hero{{padding:19px 120px 18px 17px;min-height:145px}}
        .wl-prop-hero h2{{font-size:24px}}.wl-prop-hero img{{right:-55px;height:205px;opacity:.28}}
        .wl-prop-hero--roster{{padding:19px 17px}}
        .wl-prop-hero--roster .wn-support-roster{{position:relative;float:right;z-index:0;width:145px;height:110px;margin:0 0 10px 12px;mask-image:none;opacity:1;border-radius:8px;overflow:hidden}}
        .wl-prop-hero--roster .wn-support-roster img{{height:100%;opacity:1}}}}
    </style><section class="wl-prop-hero wl-prop-hero--roster">{art}<div class="wl-prop-kicker">WARLORD CLASS · {escape(mk)}</div>
      <h2>{escape(role)} · {escape(mk)}</h2><p>{escape(order_label)} · tested moves shown when fired</p>
      <div class="wl-prop-meta">{escape(slate_label)} · {len(cards)} PRICED PLAYERS · {moves} ACTIVE MOVE TAGS</div></section>""")


def _priced_pool_table(cards: list[dict]) -> pd.DataFrame:
    from assist_routes_2026 import assist_display_tier, assist_display_name
    from assist_return_monitor import display_stats as assist_display_stats
    from move_return_grades import move_grade
    rows = []
    has_position_data = any(card.get("position_sog") for card in cards)
    has_goal_projection = any(card.get("market") == "Goal" for card in cards)
    has_points = any(card.get("market") == "Points" for card in cards)
    has_sog = any(card.get("market") == "SOG" for card in cards)
    for card in cards:
        qualified = [move for move in card["moves"] if int(move["picks"]) > 0
                     and int(move["wins"]) / int(move["picks"]) >= 0.5]
        move = max(qualified or card["moves"], key=lambda item: (
            int(item["wins"]) / int(item["picks"]) if int(item["picks"]) else -1,
            int(item["picks"]))) if card["moves"] else None
        if card.get("market") == "Assists" and card["moves"]:
            move = max(card["moves"], key=lambda item: (
                assist_display_tier(item)["priority"],
                int(item["wins"]) / int(item["picks"]) if int(item["picks"]) else -1,
                int(item["picks"])))
        if card.get("market") == "SOG" and any(item.get("sog_current") for item in card["moves"]):
            attacks = [item for item in card["moves"] if not item.get("matchup_buff")]
            move = max(attacks, key=lambda item: int(item["wins"]) / int(item["picks"])) if attacks else None
        points_tier = card.get("points_current_tier")
        if card.get("market") == "Points" and points_tier:
            move = points_tier
        elif card.get('move') is not None:
            move = card['move']
        from sog_record_display import display_stats as sog_display_stats
        from points_return_monitor import display_stats as points_display_stats
        shown_assist = (points_display_stats(move) if card.get('market')=='Points' else assist_display_stats(move) if card.get('market')=='Assists' else sog_display_stats(move) if card.get('market')=='SOG' else None) if move else None
        performance = move_grade(move)
        featured = bool(card.get("baseline_rule") and (qualified or points_tier))
        row = {
            "Player": card["player"], "Team": card["team"], "Game": f'{card["game"]} · {card.get("time") or "Start TBD"}' + (' CT' if card.get('time') and 'CT' not in card['time'] else ''),
            "Start (CT)": card.get("time") or "",
            "Lineup": card.get("lineup_status") or "Lineup pending",
            "Opp goalie": card.get("goalie_status") or "Unknown",
            "Line": card["line"], "Over odds": int(card["odds"]),
            "Book": card["book"] or "", "Model conf": card.get("confidence"),
            "Frozen move conf": card.get("move_confidence") if has_points else None,
            "Current Points move": points_tier["name"] if points_tier else "",
            "Book break-even %": round(card["book_prob"] * 100, 1) if card.get("book_prob") is not None else None,
            "Matrix": card.get("matrix") or "Unknown",
            "Featured": "Yes" if featured else "",
            "Fired move": (assist_display_name(move) if card.get("market") == "Assists" else move["name"]) if move else "",
            "Return tier": performance['tier'] if performance else "—",
            "Watch": "⚠ Recent loss" if performance and performance['watch'] else "",
            "Total ROI %": round(performance['roi'], 1) if performance else None,
            "Total units": round(performance['units'], 2) if performance else None,
            "Move record": (f'{shown_assist["hits"]}/{shown_assist["plays"]}' if shown_assist else f'{move["wins"]}/{move["picks"]}') if move else "",
            "Move %": round(100 * (shown_assist["hits"] / shown_assist["plays"] if shown_assist else int(move["wins"]) / int(move["picks"])), 1) if move else None,
            "Later record": f'{move["later_wins"]}/{move["later_picks"]}' if move and int(move["later_picks"]) else "",
            "Later %": round(100 * int(move["later_wins"]) / int(move["later_picks"]), 1)
            if move and int(move["later_picks"]) else None,
            "Reason": "Active roster · odds only; model history missing" if card.get("roster_watch") else "Current-season Points move" if points_tier else "Featured" if featured else (
                "Below current baseline" if not card.get("baseline_rule") else
                (card.get("move_block_reason") or "No frozen move fired") if not card["moves"] else
                "Fired move below 50%"),
        }
        if has_goal_projection:
            row["Tonight xG · research"] = card.get("tonight_goal_xg")
            row["Tonight 1+ % · research"] = card.get("tonight_goal_pct")
        if has_position_data:
            matchup = card.get("position_sog")
            row["Opp SOG vs position/GP"] = matchup["shots_per_game"] if matchup else None
            row["Opp position rank"] = matchup["rank"] if matchup else None
            row["Opp position GP"] = matchup["gp"] if matchup else None
        if has_sog:
            context = card.get("sog_context") or {}
            row["PK sec/opportunity"] = context.get("pk_seconds")
            row["SOG buff"] = ' · '.join(item['name'] for item in card['moves'] if item.get('matchup_buff'))
            row["Move sample BE %"] = sog_display_stats(move).get('be') if move else None
        rows.append(row)
    columns = ["Player", "Team", "Game", "Start (CT)", "Lineup", "Opp goalie", "Line", "Over odds",
               "Book", "Book break-even %", "Model conf", "Matrix", "Featured",
               "Fired move", "Move record", "Move %", "Later record", "Later %", "Reason"]
    columns[columns.index('Fired move')+1:columns.index('Fired move')+1] = ['Return tier','Watch','Total ROI %','Total units']
    if has_points:
        columns.insert(columns.index("Model conf") + 1, "Frozen move conf")
        columns.insert(columns.index("Model conf"), "Current Points move")
    if has_sog:
        columns[columns.index("Fired move"):columns.index("Fired move")] = ["PK sec/opportunity", "SOG buff", "Move sample BE %"]
    if has_goal_projection:
        columns[10:10] = ["Tonight xG · research", "Tonight 1+ % · research"]
    if has_position_data:
        columns[9:9] = ["Opp SOG vs position/GP", "Opp position rank", "Opp position GP"]
    return pd.DataFrame(rows, columns=columns)


def _render_class_shortlist(frame: pd.DataFrame, role: str,
                            expand_priced: bool = True) -> None:
    """Show every priced player, with move tags as context."""
    slate_frame, _ = _class_slate_frame(frame)
    priced = rank_priced_slate(slate_frame)
    position_data = None
    position_error = None
    if role == "Jungle" and not slate_frame.empty and "Date" in slate_frame:
        position_data, position_error = _position_sog_for_day(str(slate_frame["Date"].iloc[0]))
        _add_position_sog_to_cards(priced[role], position_data)
    featured = featured_warlords(priced)
    starts_by_game = _slate_start_times(slate_frame)
    priced = _sort_slate_boards(priced, slate_sort, starts_by_game)
    featured = _sort_slate_boards(featured, slate_sort, starts_by_game)
    total = len(priced[role])
    goal_cards = goal_display_cards(priced[role]) if role == "Carry" else []
    if goal_cards and slate_sort != "Top ranked":
        goal_cards = _sort_slate_boards({"Carry": goal_cards}, slate_sort, starts_by_game)["Carry"]
    st.subheader(f"{role} · {sum(card['move'] is not None for card in goal_cards)} named attacks · {len(goal_cards)} Goal cards of {total} priced players"
                 if role == "Carry" else f"{role} · {len(featured[role])} featured of {total} priced players")
    if total == 0:
        st.info("No posted player line and price for this class yet.")
        return
    watch = unfeatured_baselines(priced[role])
    if role == "Tank":
        watch = [card for card in watch if not card.get("points_current_tier")]
    if role == "Carry":
        st.caption('Goals Moves V3 · 8 new attacks · 7 optional exact-parent buffs · healthy existing and approved .47 routes preserved · all matched records grouped in Inspect')
        render_markable_boards({"Carry": goal_cards}, slate_frame, render=render_warlords,
                               owner_access=owner_access, setting=_owner_setting,
                               key='played_carry', limit=len(goal_cards), roles=("Carry",), show_hero=False)
        st.caption("Tonight research projection is a separate matchup-adjusted estimate. It is not the historical move % and does not affect Goal card selection. It is being graded before use as a betting edge.")
    elif featured[role]:
        if role == "Tank":
            st.caption("Points 0.5 cards use the 2026–27 Base, Heavy, and Special screens. Their dated hit rates are research results; older named move records remain in each card's fired-move list. Points 1.5 keeps its separate move tree.")
        render_markable_boards(featured, slate_frame, render=render_warlords,
                               owner_access=owner_access, setting=_owner_setting,
                               key='played_' + role, limit=len(featured[role]), roles=(role,), show_hero=False)
        st.caption("Tonight research projections appear beneath book break-even on cards after a fresh run. They use a separate matchup adjustment, do not change moves or ranks, and need forward grading before they can be treated as betting probabilities.")
    else:
        st.caption("No player clears both the current baseline and a tested move at 50%+ on this slate.")
    if role == "Support" and watch:
        from assist_return_monitor import return_panel
        from board_move_policy import pause_reason
        from goal_return_monitor import RETURN_CSS

        paused = []
        for card in watch:
            entries = [
                f'<details><summary>{escape(move["name"])} · Tracking only</summary>'
                f'<p>{escape(move["rule"])}</p>{return_panel(move, compact=False)}</details>'
                for move in card["inspect_moves"] if pause_reason(move)
            ]
            if entries:
                paused.append(f'<h4>{escape(card["player"])} · {escape(card["game"])}</h4>' + ''.join(entries))
        if paused:
            with st.expander("Inspect paused Assist moves"):
                st.html(f'<style>{RETURN_CSS}</style>' + ''.join(paused))
    st.caption("Book break-even % comes from posted odds; move percentages describe past results for that rule, not a forecast.")
    if role == "Jungle" and position_data:
        st.caption(f"Position matchup: [Shot Propz]({POSITION_SOG_URL}) current-season YTD shots allowed per game to that position; #1 allows the most. Updated {position_data['updated']}. Descriptive context only; it does not change moves or ranking.")
    elif role == "Jungle" and position_error:
        st.caption(f"Positional SOG matchup feed unavailable ({position_error}); saved SOG cards and moves are unaffected.")
    if watch and role != "Carry":
        watch_cols = ["Player", "Team", "Game", "Line", "Over odds", "Book",
                      "Book break-even %", "Model conf", "Fired move", "Move %", "Reason"]
        if role == "Tank":
            watch_cols.insert(watch_cols.index("Model conf") + 1, "Frozen move conf")
            st.subheader(f"Green Points candidates · {len(watch)} without a 50%+ named move")
            st.caption("Current Points confidence ranks these candidates. Frozen move confidence applies only to the older historical move rules. The 0.5-point Green baseline starts at 78; its early current-season results are research, not a confirmed edge.")
            st.dataframe(_priced_pool_table(watch)[watch_cols], hide_index=True,
                         use_container_width=True)
        else:
            with st.expander(f"Green baseline, no 50%+ move ({len(watch)})"):
                st.dataframe(_priced_pool_table(watch)[watch_cols], hide_index=True,
                             use_container_width=True)
    with st.expander(f"Every priced {role} player ({total})", expanded=expand_priced):
        st.dataframe(_priced_pool_table(priced[role]), hide_index=True, use_container_width=True)

def _role_for_market(mkt: str) -> dict:
    key = str(mkt or "").strip().upper()
    if key in {"GOAL", "GOALS (0.5)", "GOALS1P", "GOALS_1P", "GOALS 1+", "GOALS (1+)"}:
        key = "GOALS"
    return _ROLE_INFO.get(key, {"role": "Role", "svg": "", "cls": "wl-points", "emoji": "⭐"})

def _role_icon_html(mkt: str) -> str:
    info = _role_for_market(mkt)
    svg = info.get("svg") or ""
    cls = info.get("cls") or "wl-points"
    ico = _svg_icon(svg, info.get("role",""), cls) if svg else ""
    if not ico:
        ico = f'<span style="margin-right:6px;">{info.get("emoji","⭐")}</span>'
    return ico

def _page_title_html(page_name: str, mkt: str) -> str:
    info = _role_for_market(mkt)
    ico = _role_icon_html(mkt)
    role = info.get("role","")
    return (
        f'<h2 style="margin:0.2rem 0 0.6rem 0;">'
        f'{page_name} <span style="font-weight:600;opacity:0.85;">({ico}{role})</span>'
        f'</h2>'
    )

def _wl_why_line(icon_svg: str, text: str) -> None:
    """Render one 'Why it fires' line with optional SVG icon."""
    if icon_svg:
        st.markdown(f"{icon_svg}<span>{escape(str(text))}</span>", unsafe_allow_html=True)
    else:
        st.markdown(text)



def _wl_market_color(mk: str) -> str:
    mk = str(mk or "").strip().upper()
    # Keep these in sync with your market colors
    if mk == "GOALS":
        return "#ef4444"  # red
    if mk == "ASSISTS":
        return "#a855f7"  # purple
    if mk == "POINTS":
        return "#2563eb"  # blue
    if mk in ("SOG", "SHOTS", "SHOTS ON GOAL"):
        return "#22c55e"  # green
    return "#111827"      # slate

def _wl_dps_bar(pct: float, mk: str, *, height_px: int = 8) -> None:
    """Tiny progress bar under a WHY line to visually represent DPS (% win)."""
    try:
        p = float(pct)
    except Exception:
        return
    if math.isnan(p):
        return
    p = max(0.0, min(100.0, p))
    color = _wl_market_color(mk)

    st.markdown(
        f"""
        <div style='margin-left:26px;margin-top:2px;margin-bottom:10px;'>
          <div style='height:{height_px}px;max-width:280px;width:70%;
                      background:rgba(17,24,39,0.10);
                      border-radius:999px;overflow:hidden;'>
            <div style='width:{p:.1f}%;height:{height_px}px;
                        background:{color};
                        border-radius:999px;'></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _adj_win(win: float, n: int, k: int = 20) -> float:
    """Shrink DPS win% toward 50 as n gets smaller (presentation only)."""
    try:
        w = float(win)
        nn = int(n) if n is not None else 0
        if nn <= 0:
            return 50.0
        return 50.0 + (w - 50.0) * (nn / (nn + float(k)))
    except Exception:
        return 50.0

def _render_rank_line(best_title: str, win: float, n: int, mk: str) -> None:
    """Small rank label shown on cards/HUDs. Presentation only."""
    if not best_title:
        return
    aw = _adj_win(win, n, k=20)
    try:
        w = float(win)
    except Exception:
        w = win
    st.caption(f"🏆 Best proc: **{best_title}** • AdjWin **{aw:.1f}** • Win **{w:.1f}%** (n={int(n)})")


# =========================
# Board-style DPS filters (shared by market pages) — presentation only
# =========================
def add_best_proc_cols(df: pd.DataFrame, mk: str) -> pd.DataFrame:
    """Add DPS_* columns (Title/Win/N/Adj) using the existing probe functions.
    Presentation-only: does not change any eligibility logic.
    """
    if df is None or len(df) == 0:
        return df
    mk_u = str(mk or "").strip().upper()
    out = df.copy()

    # Compute best proc per row (safe)
    def _best_row(row):
        try:
            b = _probe_best_proc(mk_u, row.to_dict())
            if not b:
                return ("", 0.0, 0, 0.0)
            return (str(b.get("title","")), float(b.get("win",0.0)), int(b.get("n",0)), float(b.get("adj",0.0)))
        except Exception:
            return ("", 0.0, 0, 0.0)

    vals = out.apply(_best_row, axis=1, result_type="expand")
    vals.columns = ["DPS_Title", "DPS_Win", "DPS_N", "DPS_Adj"]
    out = pd.concat([out.reset_index(drop=True), vals.reset_index(drop=True)], axis=1)
    return out

def _odds_value_for_row(row: dict, mk: str) -> float | None:
    mk_u = str(mk or "").strip().upper()

    # Market-specific odds columns (best-effort). We prefer explicit *Over columns when present.
    cand: list[str] = ["Odds", "Best_Odds", "Odds_Taken"]

    if mk_u == "POINTS":
        cand = [
            "Points_Odds_Over",
            "Odds_Points", "Odds_PTS",
            "BDL_Points_Odds", "BDL_Points_Odds_1", "BDL_Points_Odds_2", "BDL_Points_Odds_3", "BDL_Points_Odds_4",
        ] + cand
    elif mk_u == "ASSISTS":
        cand = [
            "Assists_Odds_Over",
            "Odds_Assists", "Odds_AST",
            "BDL_Assists_Odds", "BDL_Assists_Odds_1", "BDL_Assists_Odds_2", "BDL_Assists_Odds_3", "BDL_Assists_Odds_4",
        ] + cand
    elif mk_u == "SOG":
        cand = [
            "SOG_Odds_Over",
            "Odds_SOG", "Odds_Sh", "Odds_Shots",
            "BDL_SOG_Odds", "BDL_SOG_Odds_1", "BDL_SOG_Odds_2", "BDL_SOG_Odds_3", "BDL_SOG_Odds_4",
        ] + cand
    elif mk_u in ("GOALS", "GOAL"):
        cand = [
            "Goal_Odds_Over",
            "Odds_Goals", "Odds_Goal",
            "BDL_Goal_Odds", "BDL_Goal_Odds_1", "BDL_Goal_Odds_2", "BDL_Goal_Odds_3", "BDL_Goal_Odds_4",
        ] + cand
    elif mk_u == "ATG":
        cand = [
            "ATG_Odds_Over",
            "Odds_ATG",
            "BDL_ATG_Odds", "BDL_ATG_Odds_1", "BDL_ATG_Odds_2", "BDL_ATG_Odds_3", "BDL_ATG_Odds_4",
        ] + cand

    for k in cand:
        if k in row:
            v = _safe_float(row.get(k, None), None)
            if v is not None and not (isinstance(v, float) and math.isnan(v)):
                return float(v)

    return None


def _line_value_for_row(row: dict, mk: str) -> float | None:
    mk_u = str(mk or "").strip().upper()
    cand = []
    if mk_u == "POINTS":
        cand = ["Points_Line","Line_Points"]
    elif mk_u == "ASSISTS":
        cand = ["Assists_Line","Line_Assists"]
    elif mk_u == "SOG":
        cand = ["SOG_Line","Line_SOG","Shots_Line"]
    elif mk_u in ("GOALS","GOAL","ATG"):
        cand = ["Goal_Line","Goals_Line","Line_Goals"]
    for k in cand:
        if k in row:
            v = _safe_float(row.get(k, None), None)
            if v is not None:
                return float(v)
    return None



def _allowed_lines_for_market(mk: str) -> list[float]:
    """Hard-allowed line values by market (prevents NaN and off-board lines)."""
    mk_u = str(mk or "").strip().upper()
    if mk_u in ("POINTS", "ASSISTS"):
        return [0.5, 1.5]
    if mk_u in ("GOALS", "GOAL"):
        return [0.5]
    if mk_u in ("SOG", "SHOTS", "SHOT", "SHOTS ON GOAL", "SHOTS_ON_GOAL"):
        return [2.5, 3.5]
    return []

def apply_dps_filters_ui(df: pd.DataFrame, mk: str, key_prefix: str = "m") -> pd.DataFrame:
    """Board-style filter bar for a single market page.
    Filters: Line, Move/Tier, Max favorite odds, Search.
    Sorting: DPS_Adj desc, DPS_N desc (ranking only).
    """
    if df is None or len(df) == 0:
        return df

    mk_u = str(mk or "").strip().upper()
    out = df.copy()

    # Ensure DPS columns exist
    if "DPS_Adj" not in out.columns:
        out = add_best_proc_cols(out, mk_u)

    # Build line + move option lists
    try:
        line_vals = sorted({lv for lv in (out.apply(lambda r: _line_value_for_row(r.to_dict(), mk_u), axis=1).tolist()) if lv is not None})
    except Exception:
                line_vals = []
    st.sidebar.subheader(f"{mk_u} — Filters")
    line_sel = st.sidebar.multiselect("Line (optional)", line_vals, default=[], key=f"{key_prefix}_line") if line_vals else []
    default_max_fav = -1000 if mk_u == "GOALS" else -250
    use_favorite_limit = st.sidebar.checkbox("Limit favorite odds", value=False,
                                             key=f"{key_prefix}_use_maxfav")
    max_fav_odds = int(st.sidebar.number_input("Max favorite odds (e.g. -250)", min_value=-1000, max_value=300, value=default_max_fav, step=5, key=f"{key_prefix}_maxfav"))
    q = st.sidebar.text_input("Search", value="", key=f"{key_prefix}_q").strip().lower()

    # Compute helper columns for filtering
    out["_Line"] = out.apply(lambda r: _line_value_for_row(r.to_dict(), mk_u), axis=1)
    out["_Odds"] = out.apply(lambda r: _odds_value_for_row(r.to_dict(), mk_u), axis=1)

    if q and "Player" in out.columns:
        out = out[out["Player"].astype(str).str.lower().str.contains(re.escape(q), na=False)]
    if line_sel:
        out = out[out["_Line"].isin(line_sel)]

    # Odds filter (favorites only): keep if odds >= max_fav_odds (e.g., -140 passes when max_fav=-150; -200 fails)
    def _odds_ok(v):
        try:
            if v is None or (isinstance(v, float) and math.isnan(v)):
                return True  # missing odds => allow
            v = float(v)
            if v < 0:
                return v >= float(max_fav_odds)
            return True
        except Exception:
            return True
    if use_favorite_limit:
        out = out[out["_Odds"].apply(_odds_ok)]

    # Sort by DPS ranking (presentation only)
    out["_dps_adj"] = pd.to_numeric(out.get("DPS_Adj", 0), errors="coerce").fillna(0.0)
    out["_dps_n"] = pd.to_numeric(out.get("DPS_N", 0), errors="coerce").fillna(0).astype(int)
    out = out.sort_values(["_dps_adj", "_dps_n"], ascending=[False, False]).drop(columns=["_dps_adj","_dps_n"], errors="ignore")

    return out


# =========================
# DPS ranking probes (presentation only)
# =========================
def _points_display_moves(r: dict) -> list[dict]:
    """Keep the 1.5 card focused while preserving every move in saved tracking."""
    moves = points_moves(r)
    if _safe_float(r.get("Points_Line")) != 1.5:
        return moves
    from points_moves_current import display_moves
    current = display_moves(moves)
    return current or [move for move in moves if move["name"] in {"DPS Tank stance", "Backbone"}]


def _probe_points_best(r: dict) -> dict | None:
    """Rank by the Points move shown as the card's main attack."""
    move = best_move(_points_display_moves(r))
    if move is None:
        return None
    from points_return_monitor import display_stats
    shown=display_stats(move)
    win = 100.0 * shown["hits"] / shown["plays"]
    return {"title": move["name"], "win": win, "n": shown["plays"],
            "adj": _adj_win(win, shown["plays"], k=20)}


def _probe_assists_best(r: dict) -> dict | None:
    """Use the current Support tier for both cards and sorting."""
    from assist_routes_2026 import assist_display_tier, assist_display_name
    from assist_return_monitor import display_stats as assist_display_stats
    moves = [m for m in _assists_mapped_moves(r) if m["kind"] != "CONTEXT"]
    if not moves:
        return None
    from warlords_night_board import _move_rank
    move = max(moves, key=_move_rank)
    shown = assist_display_stats(move)
    win = 100.0 * shown["hits"] / shown["plays"]
    return {"title": assist_display_name(move), "win": win, "n": shown["plays"],
            "adj": _adj_win(win, shown["plays"], k=20)}


def _probe_goals_best(r: dict) -> dict | None:
    """Choose the strongest active Carry move for card sorting."""
    moves = _goals_carry_moves(r)
    if not moves:
        return None
    ranked = [move for move in moves if not move["experimental"] and not move.get("matchup_buff")]
    if not ranked:
        return None
    best = max(ranked, key=_goal_family_rank)
    win = 100 * best["wins"] / best["picks"]
    return {"title": best["name"], "win": win, "n": best["picks"],
            "adj": _adj_win(win, best["picks"], k=20)}


def _probe_sog_best(r: dict) -> dict | None:
    """Use the same graded Jungle move kit as the card."""
    move = best_move(active_sog_moves(sog_moves(r)))
    if move is None:
        return None
    win = 100.0 * move["wins"] / move["picks"]
    return {"title": move["name"], "win": win, "n": move["picks"],
            "adj": _adj_win(win, move["picks"], k=20)}


def _probe_best_proc(mkt: str, r: dict) -> dict | None:
    mk = str(mkt or "").strip().upper()
    if mk == "POINTS":
        return _probe_points_best(r)
    if mk == "ASSISTS":
        return _probe_assists_best(r)
    if mk in ("GOALS","GOAL","ATG"):
        return _probe_goals_best(r)
    if mk == "SOG":
        return _probe_sog_best(r)
    return None

def _render_graded_market_hud(r, market: str) -> None:
    """Render one rule set for the card, with the exact sample behind each move."""
    is_points = market == "POINTS"
    all_moves = points_moves(r) if is_points else sog_moves(r)
    moves = _points_display_moves(r) if is_points else active_sog_moves(all_moves)
    line_key = "Points_Line" if is_points else "SOG_Line"
    line = _safe_float(r.get(line_key))
    if is_points:
        role = "Fortress Tank" if line == 0.5 else "DPS Tank" if line == 1.5 else "Tank"
    else:
        role = "Jungle" if line == 2.5 else "Sniper" if line == 3.5 else "Jungle"
    st.markdown(f"### {market} — {role} ({line:g})" if line is not None else f"### {market} — {role}")
    st.caption(
        "Historical graded picks · one main attack with a Power Tier enhancement"
        if is_points and line == 1.5 else
        "Historical graded picks · overlapping moves · TRACK means watch on new slates"
    )
    if is_points and line == 1.5:
        research = _points15_research_context(r)
        if research["eligible"]:
            labels = []
            if research["pp_pressure"]:
                labels.append("PP pressure")
            if research["shot_generator"]:
                labels.append("5v5 shot generator")
            if research["dual"]:
                labels.append("dual profile")
            if research["stingy_defense"]:
                labels.append("stingy 5v5 defense caution")
            measurements = []
            for value, name, digits in (
                (research["pp_xgf60"], "PP on-ice xGF/60", 1),
                (research["attempts60"], "5v5 attempts/60", 1),
                (research["opp_hdca60"], "opponent 5v5 HDCA/60", 2),
            ):
                if value is not None:
                    measurements.append(f"{name} {value:.{digits}f}")
            st.caption("1.5-point research · " + (" · ".join(labels) or "no tag") +
                       " | " + (" · ".join(measurements) or "metrics pending") +
                       " · tracking only; no move or card change")
    if not moves:
        st.caption("No tested move fires at this line, color, and confidence.")
        return

    if is_points and line == 1.5:
        main = next((move for move in moves if move["name"] == "Backbone"), moves[0])
        rate = 100.0 * main["wins"] / main["picks"]
        later = 100.0 * main["later_wins"] / main["later_picks"]
        _wl_why_line(
            _svg_icon(main["icon"], main["name"], "wl-points"),
            f"{main['name']} — {main['rule']} · {main['wins']}/{main['picks']} ({rate:.1f}%)"
            f" · Later {main['later_wins']}/{main['later_picks']} ({later:.1f}%)",
        )
        power = next((move for move in all_moves if move["name"] == "Blade Impale (Power Tier)"), None)
        if power is not None:
            st.caption("Power Tier enhancement active · included in Backbone, not an additional pick")
        _render_rank_line(main["name"], rate, main["picks"], market)
        return

    icon_class = "wl-points" if is_points else "wl-sog"
    groups = ("STANCE", "FLOOR", "TIER", "ENV", "SUPPORT", "HEAVY", "SPECIAL", "CRIT", "ULTIMATE")
    for kind in groups:
        active = [move for move in moves if move["kind"] == kind]
        if not active:
            continue
        st.markdown(f"**{kind.title()}**")
        for move in active:
            rate = 100.0 * move["wins"] / move["picks"]
            later = 100.0 * move["later_wins"] / move["later_picks"]
            label = ("TRACK · " if move["track"] else "") + move["name"]
            _wl_why_line(
                _svg_icon(move["icon"], move["name"], icon_class),
                f"{label} — {move['rule']} · {move['wins']}/{move['picks']} ({rate:.1f}%)"
                f" · Later {move['later_wins']}/{move['later_picks']} ({later:.1f}%)",
            )
            _wl_dps_bar(rate, market)

    best = best_move(moves)
    if best is not None:
        _render_rank_line(best["name"], 100*best["wins"]/best["picks"], best["picks"], market)


def _render_sog_combat_hud(r) -> None:
    _render_graded_market_hud(r, "SOG")


def _render_points_combat_hud(r: dict) -> None:
    _render_graded_market_hud(r, "POINTS")


def _render_assists_combat_hud(r) -> None:
    """ASSISTS Combat HUD (presentation-only).
    Does NOT change eligibility or EV logic — only explains signals.
    """
    import math
    pp_toi_pct = float('nan')  # SAFETY: prevent NameError if feature pull block is edited

    mk = "ASSISTS"
    market_cls = "wl-assists"

    # ---- stance (Gate to Valhalla) ----
    line = _safe_float(r.get("Assists_Line"))
    if line is None:
        line = _safe_float(r.get("Line_Assists"))
    mat = str(r.get("Matrix_Assists", r.get("Matrix_A", "")) or "").strip().upper()
    conf = _safe_float(r.get("Conf_Assists", r.get("Conf_A", 0))) or 0.0

    stance_ok = (mat in {"GREEN", "🟢"}) and ((line == 0.5) or (line is None)) and (conf >= 80)

    # ---- feature pulls (safe) ----
    ixa_pct    = _safe_float(r.get("iXA%"), default=float("nan"))
    pp_ix      = _safe_float(r.get("PP_iXA60", r.get("PP_iXA_60")), default=float("nan"))
    team_gf_l5 = _safe_float(r.get("Team_GF_L5"), default=float("nan"))
    ppp10      = _safe_float(r.get("PPP10_total"), default=float("nan"))
    assists_mu = _safe_float(r.get("Assists_mu"), default=float("nan"))
    goalie_weak = _safe_float(r.get("Goalie_Weak"), default=float("nan"))
    opp_sv     = _safe_float(r.get("Opp_SV"), default=float("nan"))

    # ---- DPS anchors (your tracker) ----
    DPS = {
        "staff": {"n": 733, "win": 51.2},
        "odin": {"n": 392, "win": 54.3},

        "arcane_3": {"n": 439, "win": 56.3},
        "arcane_4": {"n": 319, "win": 58.0},
        "arcane_5": {"n": 201, "win": 61.2},
        "arcane_6": {"n": 99,  "win": 60.6},

        "runic": {"n": 317, "win": 59.6},      # PP_iXA60 >= 3.5
        "runic_2": {"n": 210, "win": 63.3},    # PP_iXA60 >= 4.0

        "silent_1": {"n": 275, "win": 61.1},   # mu >= 1.15
        "silent_2": {"n": 178, "win": 64.0},   # mu >= 1.30
        "silent_3": {"n": 49,  "win": 69.4},   # mu >= 1.62

        "valhalla": {"n": 140, "win": 60.7},   # Conf >= 90 label (inside base shell)
        "odins_blessing": {"n": 40, "win": 77.5},  # Goalie_Weak >= 90 (ENV)

        "arcane_alignment": {"n": 62, "win": 72.6},    # mu + heater offense
        "rune_orchestration": {"n": 72, "win": 72.2},  # PP + mu stack (locked heuristic)

        "magic": {"n": 130, "win": 63.8},              # iXA% >= 99
        "supernova_overdrive": {"n": 64, "win": 75.0}, # convergence

        "arcane_transcendence": {"n": 45, "win": 77.8},  # Conf≥88 + PPP10≥3 + PP_TOI%≥17
        "arcane_supernova": {"n": 30, "win": 83.3},       # Arcane Transcendence + Team_GF_L5≥20 (≈ GF_Avg_L5≥3.9)

        "stars_aligned_a": {"n": 163, "win": 65.6},       # Conf≥88 + iXA%≥96
        "stars_aligned_b": {"n": 118, "win": 65.3},       # Conf≥90 + iXA%≥95
    }

    # ---- proc logic (signals only; NOT gates) ----
    staff_on = stance_ok

    odin_on = staff_on and (not math.isnan(ixa_pct)) and (ixa_pct >= 95.0)

    # Arcane Channel ladder (PPP10_total) — highest tier only
    arcane_key = None
    if staff_on and (not math.isnan(ppp10)):
        if ppp10 >= 6:
            arcane_key = "arcane_6"
        elif ppp10 >= 5:
            arcane_key = "arcane_5"
        elif ppp10 >= 4:
            arcane_key = "arcane_4"
        elif ppp10 >= 3:
            arcane_key = "arcane_3"

    # Runic ladder (PP_iXA60) — highest tier only
    runic_key = None
    if staff_on and (not math.isnan(pp_ix)):
        if pp_ix >= 4.0:
            runic_key = "runic_2"
        elif pp_ix >= 3.5:
            runic_key = "runic"

    # Silent ladder (mu) — highest tier only
    silent_key = None
    if staff_on and (not math.isnan(assists_mu)):
        if assists_mu >= 1.62:
            silent_key = "silent_3"
        elif assists_mu >= 1.30:
            silent_key = "silent_2"
        elif assists_mu >= 1.15:
            silent_key = "silent_1"

    valhalla_on = staff_on and (conf >= 90)
    odins_blessing_on = staff_on and (not math.isnan(goalie_weak)) and (goalie_weak >= 90)

    arcane_alignment_on = (
        staff_on
        and (not math.isnan(assists_mu)) and (assists_mu >= 1.30)
        and (not math.isnan(team_gf_l5)) and (team_gf_l5 >= 20)
    )

    rune_orchestration_on = (
        staff_on
        and (not math.isnan(pp_ix)) and (pp_ix >= 4.0)
        and (not math.isnan(assists_mu)) and (assists_mu >= 1.30)
    )

    magic_on = staff_on and (not math.isnan(ixa_pct)) and (ixa_pct >= 99.0)

    # Stars Aligned — adaptive tiers (show highest)
    stars_tier = None
    stars_key = None
    if staff_on and (not math.isnan(ixa_pct)):
        if (conf >= 90) and (ixa_pct >= 95):
            stars_tier = "Tier B: Conf ≥ 90 + observed assist rank ≥ 95"
            stars_key = "stars_aligned_b"
        elif (conf >= 88) and (ixa_pct >= 96):
            stars_tier = "Tier A: Conf ≥ 88 + observed assist rank ≥ 96"
            stars_key = "stars_aligned_a"

    arcane_transcendence = (
        staff_on
        and (conf >= 88)
        and (not math.isnan(ppp10)) and (ppp10 >= 3)
        and (not math.isnan(pp_toi_pct)) and (pp_toi_pct >= 17)
    )

    arcane_supernova = (
        arcane_transcendence
        and (not math.isnan(team_gf_l5)) and (team_gf_l5 >= 20)  # ≈ GF_Avg_L5 ≥ 3.9
    )

    supernova_overdrive = (
        staff_on
        and (conf >= 80)
        and (not math.isnan(ixa_pct)) and (ixa_pct >= 95.0)
        and (not math.isnan(pp_ix)) and (pp_ix >= 3.7)
        and (not math.isnan(team_gf_l5)) and (team_gf_l5 >= 20)
    )

    # ---- render ----
    st.markdown("**STANCE**")
    if staff_on:
        st.markdown(
            f"{_svg_icon('valhalla.svg','Valhalla Gate',market_cls)} Gate: Green + 0.5 + Conf ≥ 80 (EV ignored)",
            unsafe_allow_html=True,
        )
    else:
        st.write("Not inside Gate stance (check Matrix/Line/Conf).")

    st.markdown("**MOVES**")

    def _goals_best_tier_tag(b: dict) -> str:

        """Return highest GOALS tier tag (beta), conf-free."""

        opp = _num(b.get("oppsog", b.get("oppsog_l10", b.get("Opp_SOG_Against_L10", 0))), 0)

        xga = _num(b.get("xga", b.get("opp_5v5_xGA60", b.get("opp_xga60", 0))), 0)

        ixg = b.get("ixg", b.get("iXG%", b.get("iXG_Pct", b.get("ixg_pct", 0))))

        ixg = _num(ixg, 0)

        gf = b.get("team_gf_avg_l5", b.get("Team_GF_Avg_L5", 0))

        gf = _num(gf, 0)


        if (opp >= 29) and (gf >= 3.9) and (xga >= 2.52) and (ixg >= 97):

            return "Ragnarök"

        if (opp >= 29) and (gf >= 3.7) and (xga >= 2.55):

            return "Valhalla"

        if (opp >= 29) and (gf >= 3.3) and (xga >= 2.49) and (ixg >= 94):

            return "Smash"

        if (ixg >= 97) and (xga >= 2.49):

            return "Armor Core"

        if (ixg >= 94) and (xga >= 2.55):

            return "Fury Core"

        if (opp >= 29) and (gf >= 2.5):

            return "Funnel Carry"

        return ""




    tier_tag = _goals_best_tier_tag(r)
    if tier_tag:
        st.markdown(f"- **Top Tier:** {tier_tag}")

    moves_rendered = 0

    # Rank label tracking (presentation only)
    _best_title = ""
    _best_win = None
    _best_n = 0
    _best_aw = -1.0
    def _track_best(label: str, win: float, n: int) -> None:
        nonlocal _best_title, _best_win, _best_n, _best_aw
        aw = _adj_win(win, n, k=20)
        nn = int(n) if n is not None else 0
        if (aw > _best_aw) or (abs(aw - _best_aw) < 1e-9 and nn > _best_n):
            _best_aw = aw
            _best_title = label
            _best_win = float(win)
            _best_n = nn



    def _move_line(icon_file: str, label: str, dps_key: str = None, extra: str = ""):
        nonlocal moves_rendered
        ico = _svg_icon(icon_file, label, market_cls)
        tail = f" — {extra}" if extra else ""
        st.markdown(f"{ico} <b>{label}</b>{tail}", unsafe_allow_html=True)
        if dps_key and (dps_key in DPS):
            _track_best(label, DPS[dps_key]["win"], DPS[dps_key]["n"])
            st.caption(f"n={DPS[dps_key]['n']} • Win%={DPS[dps_key]['win']:.1f}")
            _wl_dps_bar(DPS[dps_key]["win"], mk)
        moves_rendered += 1

    # Always show Staff inside Gate so the section never looks empty.
    if staff_on:
        _move_line("staff.svg", "Staff (Base Shell)", "staff", "Matrix Green + Line 0.5 + Conf ≥ 80")

    if odin_on:
        _move_line("odins_arcane_orb.svg", "Odin (Role Engine)", "odin", "observed assist rank ≥ 95")

    if arcane_key:
        tier_map = {
            "arcane_3": "Arcane Channel I (PPP10 ≥ 3)",
            "arcane_4": "Arcane Channel II (PPP10 ≥ 4)",
            "arcane_5": "Arcane Channel III (PPP10 ≥ 5)",
            "arcane_6": "Arcane Channel CRIT (PPP10 ≥ 6)",
        }
        _move_line("arcane_channel_iii.svg" if arcane_key in {"arcane_5","arcane_6"} else "arcane_channel_ii.svg",
                   tier_map.get(arcane_key, "Arcane Channel"), arcane_key)

    if runic_key:
        tier_map = {"runic": "Runic Infusion (weighted PP assists/60 ≥ 3.5)", "runic_2": "Runic Infusion II (weighted PP assists/60 ≥ 4.0)"}
        _move_line("runic_infusion.svg", tier_map.get(runic_key, "Runic Infusion"), runic_key)

    if silent_key:
        tier_map = {
            "silent_1":"Silent Distributor I (μ ≥ 1.15)",
            "silent_2":"Silent Distributor II (μ ≥ 1.30)",
            "silent_3":"Silent Distributor CRIT (μ ≥ 1.62)",
        }
        _move_line("arcane_channel_i.svg", tier_map.get(silent_key, "Silent Distributor"), silent_key)

    if valhalla_on:
        _move_line("valhalla.svg", "Valhalla (Confidence Spike)", "valhalla", "Conf ≥ 90")

    if odins_blessing_on:
        _move_line("odins-eye.svg", "Odin’s Blessing (Goalie Weak)", "odins_blessing", "Goalie_Weak ≥ 90")

    if arcane_alignment_on:
        _move_line("stars.svg", "Arcane Alignment", "arcane_alignment", "μ ≥ 1.30 + Team_GF_L5 ≥ 20")

    if rune_orchestration_on:
        _move_line("runic_infusion.svg", "Rune Orchestration", "rune_orchestration", "weighted PP assists/60 ≥ 4.0 + μ ≥ 1.30")

    if magic_on:
        _move_line("magic_mans_transcendence.svg", "Magic Man (Elite Creator Core)", "magic", "observed assist rank ≥ 99")

    if stars_tier:
        _move_line("stars.svg", "Stars Aligned", stars_key, stars_tier)

    if arcane_transcendence:
        _move_line("magic_mans_transcendence.svg", "Arcane Transcendence", "arcane_transcendence",
                   "Conf ≥ 88 + PPP10 ≥ 3 + PP_TOI% ≥ 17")

    if arcane_supernova:
        _move_line("supernova.svg", "Arcane Supernova", "arcane_supernova",
                   "Arcane Transcendence + Team_GF_L5 ≥ 20 (≈ GF_Avg_L5 ≥ 3.9)")

    if supernova_overdrive:
        _move_line("supernova.svg", "Supernova Overdrive", "supernova_overdrive",
                   "Conf ≥ 80 + observed assist rank ≥ 95 + weighted PP assists/60 ≥ 3.7 + Team_GF_L5 ≥ 20")

    
    # Rank label (best active proc)
    if _best_title and _best_win is not None:
        _render_rank_line(_best_title, _best_win, _best_n, mk)

    if moves_rendered == 0:
        st.caption("No procs fired (inside gate).")


def _render_assists_mapped_hud(r) -> None:
    """Show the 2026–27 Assist move tree and the strongest fired tier."""
    moves = _assists_mapped_moves(r)
    st.markdown("**Combat HUD (ASSISTS):**")
    if not moves:
        st.caption("No 2026–27 Assist move fires on this row.")
        return
    primary = _probe_assists_best(r)
    if primary:
        st.caption(f"Primary move: {primary['title']} · {primary['win']:.1f}% ({primary['n']} saved plays)")
    for kind in ("CRIT", "SPECIAL", "VOLUME", "STANCE", "CONTEXT"):
        active = [move for move in moves if move["kind"] == kind]
        if not active:
            continue
        st.markdown(f"**{kind.title()}**")
        for move in active:
            win = 100 * move["wins"] / move["picks"]
            _wl_why_line(
                _svg_icon(move["icon"], move["name"], "wl-assists"),
                f"{move['name']} — {move['rule']} • 2026–27 assists "
                f"{move['wins']}/{move['picks']} ({win:.1f}%)",
            )
            _wl_dps_bar(win, "ASSISTS")
    if primary:
        _render_rank_line(primary["title"], primary["win"], primary["n"], "ASSISTS")


def _render_goals_combat_hud(r) -> None:
    """Show the current-season Goal 0.5 Carry moves; display only."""
    moves = _goals_carry_moves(r)
    st.markdown("**Combat HUD (GOALS Carry):**")
    if not moves:
        st.caption("No current-season named Goal attack fires on this row.")
        return
    for kind in ("BASE ATTACK", "HEAVY ATTACK", "SPECIAL ATTACK", "CRIT", "ULTIMATE ATTACK", "MATCHUP BUFF"):
        active = [move for move in moves if move["kind"] == kind]
        if not active:
            continue
        st.markdown(f"**{kind.title()}**")
        if kind == "ULTIMATE ATTACK":
            st.caption("Current-season research sample; track the next graded slates.")
        for move in active:
            win = 100 * move["wins"] / move["picks"]
            _wl_why_line(
                _svg_icon(move["icon"], move["name"], "wl-goals"),
                f"{'EXPLORATORY • ' if move['experimental'] else ('CRIT • ' if move['crit'] else '')}{move['name']} — {move['condition']} • "
                f"2026–27 goals {move['wins']}/{move['picks']} ({win:.1f}%)",
            )
            _wl_dps_bar(win, "GOALS")
    best = _probe_goals_best(r)
    if best:
        _render_rank_line(best["title"], best["win"], best["n"], "GOALS")


def _render_why_it_fires_rich(mkt: str, r, tags: str = "") -> None:
    """Presentation-only rich WHY block. Does not change any gates/logic."""

    mk = str(mkt or "").strip().upper()

    # Role line (replaces legacy Tags/Badges)
    if mk == "POINTS":
        _pl = _safe_float(r.get("Points_Line"))
        _pl = 0.0 if _pl is None else float(_pl)
        _role = "Fortress Tank" if _pl <= 0.75 else "DPS Tank"
        _ico = _role_icon_html("POINTS")
        st.markdown(
            f"**Role:** <span style='display:inline-flex;align-items:center;'>{_ico}<b>{_role}</b></span>",
            unsafe_allow_html=True
        )
    else:
        _info = _role_for_market(mkt)
        _ico = _role_icon_html(mkt)
        st.markdown(
            f"**Role:** <span style='display:inline-flex;align-items:center;'>{_ico}<b>{_info.get('role','')}</b></span>",
            unsafe_allow_html=True
        )

    # SOG: show Role then Combat HUD (SOG) and stop (SOG HUD prints its own block)
    if mk == "SOG":
        _render_sog_combat_hud(r)
        return

    if mk == "POINTS":
        _render_points_combat_hud(r)
        return

    if mk == "ASSISTS":
        _render_assists_mapped_hud(r)
        return

    if mk == "GOALS":
        _render_goals_combat_hud(r)
        return

    # Legacy tags/badges hidden (keep var defined to avoid NameError)
    tags_s = ""

# --- Engine checklist (market-pure; presentation only) ---
    mk = str(mkt or "").strip().upper()

    
    
    if mk == "GOALS":
        # GOALS combat HUD (Beta). Clean: show only the highest tier per lane.
        # Stance (locked): Line=0.5, Matrix=Green, Conf>=80 (EV ignored)
        line = _safe_float(r.get("Goal_Line", None), 0.0) or 0.0
        mat = str(r.get("Matrix_Goal", "") or "").strip().lower()
        conf = _safe_float(r.get("Conf_Goal_Move", r.get("Conf_Goal")), None)

        stance_ok = bool(line == 0.5 and mat.startswith("g") and (conf is not None and conf >= 80))

        # Core inputs (new GOALS lanes)
        xga   = _safe_float(r.get("opp_5v5_xGA60", None), None)
        oppsog = _safe_float(r.get("Opp_SOG_Against_L10", None), None)
        # iXG% can come under different column spellings
        ixg = None
        for k in ("iXG%", "iXG_pct", "iXG_Pct", "ixg_pct", "ixg%"):
            if k in r:
                ixg = _safe_float(r.get(k, None), None)
                if ixg is not None:
                    break
        share = None
        for k in ("Player_5v5_SOG_Share", "Player_5v5_SOG_Share_Pct", "Player_5v5_SOGShare"):
            if k in r:
                share = _safe_float(r.get(k, None), None)
                if share is not None:
                    break
        drought_g = _safe_float(r.get("Drought_G", None), None)

        # --- DPS anchors (final from this chat) ---
        DPS = {
            "base": {"n": 423, "win": 34.3},
            "armor_shred": {"n": 61, "win": 52.5},
            "armor_buff":  {"n": 234, "win": 28.2},

            "fenrir_34": {"n": 55, "win": 56.4},
            "fenrir_36": {"n": 28,  "win": 60.7},

            "fury_35": {"n": 38, "win": 58.3},
            "fury_37": {"n": 76,  "win": 52.6},       # + xGA >= 2.49
            "fury_38": {"n": 57,  "win": 59.6},       # + iXG% >= 93.5
            "fury_40": {"n": 52,  "win": 63.5},       # + iXG% >= 94

            "tyrs_wrath_unleashed": {"n": 25, "win": 72.0},  # OppSOG>=29 & Share>=15 & xGA>=2.52 & iXG>=94

            "armor_annihilation": {"n": 66, "win": 54.5},    # iXG%>=97 & xGA>=2.52
            "smash":             {"n": 52, "win": 57.7},     # armor_annihilation + Conf>=91
            "valhalla":          {"n": 44, "win": 61.4},     # armor_annihilation + Conf>=95

            "shredded_armor_finisher": {"n": 87, "win": 50.6},   # xGA>=2.52 & iXG%>=95

            "fury_shredder": {"n": 15, "win": 73.3},         # xGA>=2.52 & iXG>=94 & OppSOG>=29 & Drought_G>=2
        }

        base_win = DPS["base"]["win"]

        st.markdown("**Combat HUD (GOALS):**")

        opp_lane_28 = bool(oppsog is not None and oppsog >= 28)

        # Lane flags
        opp_lane = bool(oppsog is not None and oppsog >= 29)
        env_249  = bool(xga is not None and xga >= 2.49)
        env_252  = bool(xga is not None and xga >= 2.52)

        # Tyr’s Wrath Unleashed (signature) — if active, it replaces Fury lines for cleanliness
        tyr_on = bool(opp_lane and env_252 and (share is not None and share >= 15) and (ixg is not None and ixg >= 97))

        if tyr_on:
            _wl_why_line(
                _svg_icon("fury.svg", "Tyr’s Wrath Unleashed", "wl-goals"),
                f"Tyr’s Wrath Unleashed — OppSOG≥29 + Share≥15 + xGA≥2.52 + iXG≥97  •  DPS {DPS['tyrs_wrath_unleashed']['win']}% (n={DPS['tyrs_wrath_unleashed']['n']})  (Δ {DPS['tyrs_wrath_unleashed']['win']-base_win:+.1f})",
            )
            _wl_dps_bar(DPS["tyrs_wrath_unleashed"]["win"], "GOALS")

        # 3) Replacement GOALS lanes — distinct tested paths only
        elite_funnel = bool((conf is not None and conf >= 90) and opp_lane_28)
        if elite_funnel:
            _wl_why_line(
                _svg_icon("fury.svg", "Elite Funnel", "wl-goals"),
                f"Elite Funnel — Conf {conf:.0f} ≥ 90 + OppSOG_L10 {oppsog:.0f} ≥ 28  •  DPS {DPS['fury_35']['win']}% (n={DPS['fury_35']['n']})",
            )
            _wl_dps_bar(DPS["fury_35"]["win"], "GOALS")

        finisher_funnel = bool((conf is not None and conf >= 85) and opp_lane_28 and (ixg is not None and ixg >= 95))
        if finisher_funnel:
            _wl_why_line(
                _svg_icon("fenrir_claw.svg", "Finisher Funnel", "wl-goals"),
                f"Finisher Funnel — Conf {conf:.0f} ≥ 85 + OppSOG_L10 {oppsog:.0f} ≥ 28 + iXG {ixg:.1f} ≥ 95  •  DPS {DPS['fenrir_34']['win']}% (n={DPS['fenrir_34']['n']})",
            )
            _wl_dps_bar(DPS["fenrir_34"]["win"], "GOALS")

        hot_team_pressure = bool((conf is not None and conf >= 85) and opp_lane_28 and (team_gf is not None and team_gf >= 3.5))
        if hot_team_pressure:
            _wl_why_line(
                _svg_icon("armor_shred.svg", "Hot Team Pressure", "wl-goals"),
                f"Hot Team Pressure — Conf {conf:.0f} ≥ 85 + OppSOG_L10 {oppsog:.0f} ≥ 28 + Team_GF_Avg_L5 {team_gf:.1f} ≥ 3.5  •  DPS {DPS['armor_shred']['win']}% (n={DPS['armor_shred']['n']})",
            )
            _wl_dps_bar(DPS["armor_shred"]["win"], "GOALS")

        # 5) Premium tiers (Special / Ultimate) — show highest only
        armor_annihilation = bool((ixg is not None and ixg >= 97) and env_252)
        smash = bool(armor_annihilation and (conf is not None and conf >= 91))
        valhalla = bool(armor_annihilation and (conf is not None and conf >= 95))

        if valhalla:
            _wl_why_line(
                _svg_icon("valhalla.svg", "FOR VALHALLA! (Ultimate)", "wl-goals"),
                f"FOR VALHALLA! — Armor Annihilation + Conf≥95  •  DPS {DPS['valhalla']['win']}% (n={DPS['valhalla']['n']})",
            )
            _wl_dps_bar(DPS["valhalla"]["win"], "GOALS")
        elif smash:
            _wl_why_line(
                _svg_icon("smash.svg", "Warlord Smash Attack (Special)", "wl-goals"),
                f"Warlord Smash Attack — Armor Annihilation + Conf≥91  •  DPS {DPS['smash']['win']}% (n={DPS['smash']['n']})  (Δ {DPS['smash']['win']-base_win:+.1f})",
            )
            _wl_dps_bar(DPS["smash"]["win"], "GOALS")

        # -------------------------
        # STACK PROCS (clean): show only the procs that are truly active
        # -------------------------
        fury_shredder = bool(env_252 and opp_lane and (ixg is not None and ixg >= 94) and (drought_g is not None and drought_g >= 2))

        shredded_armor_finisher = bool(env_252 and (ixg is not None and ixg >= 95))
        if armor_annihilation or fury_shredder or shredded_armor_finisher:
            st.markdown(
                "<div style='margin-top:6px;font-size:13px;font-weight:900;opacity:0.85;'>⚡ STACK PROCS</div>",
                unsafe_allow_html=True,
            )

        if armor_annihilation:
            _wl_why_line(
                _svg_icon("stack_armor_annihilation.svg", "Armor Annihilation", "wl-goals"),
                f"Armor Annihilation — iXG≥97 + xGA≥2.52  •  DPS {DPS['armor_annihilation']['win']}% (n={DPS['armor_annihilation']['n']})  (Δ {DPS['armor_annihilation']['win']-base_win:+.1f})",
            )
            _wl_dps_bar(DPS["armor_annihilation"]["win"], "GOALS")

            if shredded_armor_finisher:
                _wl_why_line(
                    _svg_icon("armor_shred.svg", "Shredded Armor Finisher", "wl-goals"),
                    f"Shredded Armor Finisher — iXG≥95 + xGA≥2.52  •  DPS {DPS['shredded_armor_finisher']['win']}% (n={DPS['shredded_armor_finisher']['n']})  (Δ {DPS['shredded_armor_finisher']['win']-base_win:+.1f})",
                )
                _wl_dps_bar(DPS["shredded_armor_finisher"]["win"], "GOALS")

        if fury_shredder:
            _wl_why_line(
                _svg_icon("stack_fury_shredder.svg", "Fury Shredder", "wl-goals"),
                f"Fury Shredder — Funnel core + Drought_G≥2  •  DPS {DPS['fury_shredder']['win']}% (n={DPS['fury_shredder']['n']})  (Δ {DPS['fury_shredder']['win']-base_win:+.1f})",
            )
            _wl_dps_bar(DPS["fury_shredder"]["win"], "GOALS")

    elif mk == "POINTS":
        try:
            rg = float(r.get('Reg_Gap_P10', 0) or 0)
        except Exception:
            rg = 0.0
        st.markdown(f"**MAIN:** 🔥 REG GAP 2.5+ (Reg_Gap_P10 {rg:.2f})")
        if tags_s:
            pass  # tags hidden
    elif mk == "SOG":
        try:
            rg = float(r.get('Reg_Gap_S10', 0) or 0)
        except Exception:
            rg = 0.0
        try:
            line = float(r.get('SOG_Line', 0) or 0)
        except Exception:
            line = 0.0
        st.markdown(f"**MAIN:** 🎯 REG GAP SWEET SPOT (Reg_Gap_S10 {rg:.2f})")
        st.markdown(f"**Line:** {line}")
        if tags_s:
            pass  # tags hidden
    else:
        st.markdown(f"**MAIN:** {tags_s if tags_s else '—'}")

    # SUPPORT: show the compact model context line (matrix/conf/ev/heat/gap/drought) if present
    try:
        ctx = []
        # generic picks, mkt-specific keys are passed via r already
        # (caller provides the right row for the mkt page)
        # We'll try common fields used across the app; missing cols are fine.
        # Matrix / Conf / EV / Heat
        _mx = None
        _cp = None
        _ev = None
        _ht = None
        _rg = None
        _dr = None

        if mkt.upper() == "POINTS":
            _mx = str(r.get("Matrix_Points", "") or "").strip()
            _cp = r.get("Conf_Points", None)
            _ev = r.get("Points_EV%", None)
            _ht = str(r.get("Reg_Heat_P", "") or "").strip()
            _rg = r.get("Reg_Gap_P10", None)
            _dr = r.get("Drought_P", None)

        elif mkt.upper() == "ASSISTS":
            _mx = str(r.get("Matrix_Assists", "") or "").strip()
            _cp = r.get("Conf_Assists", None)
            _ev = r.get("Assists_EV%", None)
            _ht = str(r.get("Reg_Heat_A", "") or "").strip()
            _rg = r.get("Reg_Gap_A10", None)
            _dr = r.get("Drought_A", None)
        elif mkt.upper() in ("SOG", "SHOTS"):
            _mx = str(r.get("Matrix_SOG", "") or "").strip()
            _cp = r.get("Conf_SOG", None)
            _ev = r.get("SOG_EV%", None)
            _ht = str(r.get("Reg_Heat_S", "") or "").strip()
            _rg = r.get("Reg_Gap_S10", None)
            _dr = r.get("Drought_SOG", None)
            if _dr is None or _dr == "":
                _dr = r.get("Drought_S", None)

        if _mx:
            ctx.append(f"Matrix: {_mx}")
        if _cp is not None and _cp != "":
            try:
                ctx.append(f"Conf: {float(_cp):.0f}")
            except Exception:
                ctx.append(f"Conf: {_cp}")
        if _ev is not None and _ev != "":
            try:
                ctx.append(f"EV%: {float(_ev):.1f}")
            except Exception:
                ctx.append(f"EV%: {_ev}")
        if _ht:
            ctx.append(f"Heat: {_ht}")
        if _rg is not None and _rg != "" and not (isinstance(_rg, float) and math.isnan(_rg)):
            try:
                ctx.append(f"Gap10: {float(_rg):.2f}")
            except Exception:
                ctx.append(f"Gap10: {_rg}")
        if _dr is not None and _dr != "" and not (isinstance(_dr, float) and math.isnan(_dr)):
            try:
                ctx.append(f"Drought: {int(float(_dr))}")
            except Exception:
                ctx.append(f"Drought: {_dr}")

        st.markdown("**SUPPORT:**")
        st.caption(" | ".join(ctx) if ctx else "—")
        # Support windows (presentation-only; columns come from tracker)
        try:
            _suffix = {"POINTS":"Points","ASSISTS":"Assists","SOG":"SOG","SHOTS":"SOG"}.get(mkt.upper(), "")
            if _suffix:
                # L10 / L20 / L40 tier + rate + diff
                for _w in (10, 20, 40):
                    _tier = str(r.get(f"L{_w}_Tier_{_suffix}", "") or "").strip()
                    _rate = r.get(f"L{_w}_Rate_{_suffix}", None)
                    _diff = r.get(f"L{_w}_Diff_{_suffix}", None)

                    parts = []
                    if _tier:
                        parts.append(f"Tier {_tier}")

                    try:
                        if _rate is not None and _rate != "" and not (isinstance(_rate, float) and math.isnan(_rate)):
                            parts.append(f"Rate {float(_rate):.2f}")
                    except Exception:
                        pass

                    try:
                        if _diff is not None and _diff != "" and not (isinstance(_diff, float) and math.isnan(_diff)):
                            parts.append(f"Diff {float(_diff):+.2f}")
                    except Exception:
                        pass

                    if parts:
                        st.caption(f"L{_w}: " + " | ".join(parts))

                # Window Signal: stability + trend across diffs
                try:
                    def _num_or_none(v):
                        try:
                            if v is None:
                                return None
                            if isinstance(v, str) and not v.strip():
                                return None
                            x = float(v)
                            if math.isnan(x):
                                return None
                            return x
                        except Exception:
                            return None

                    def _calc_diff_from_rate(_w: int):
                        # Prefer explicit Diff column; otherwise derive from Rate - Line (accuracy-first).
                        d = _num_or_none(r.get(f"L{_w}_Diff_{_suffix}", None))
                        if d is not None:
                            return d
                        rate = _num_or_none(r.get(f"L{_w}_Rate_{_suffix}", None))
                        line_col = {"Points": "Points_Line", "Assists": "Assists_Line", "SOG": "SOG_Line"}.get(_suffix, "")
                        line = _num_or_none(r.get(line_col, None)) if line_col else None
                        if rate is None or line is None:
                            return None
                        return float(rate) - float(line)

                    _d10 = _calc_diff_from_rate(10)
                    _d20 = _calc_diff_from_rate(20)
                    _d40 = _calc_diff_from_rate(40)

                    _badge, _score, _trend = _trend_badge_score(mkt, _d10, _d20, _d40)

                    if _badge:
                        if _trend:
                            st.caption(f"Window Signal: {_badge} ({_score}/100) • Trend: {_trend}")
                        else:
                            st.caption(f"Window Signal: {_badge} ({_score}/100)")
                except Exception:
                    pass
        except Exception:
            pass

    except Exception:
        st.markdown("**SUPPORT:**")
        st.caption("—")

    # TONIGHT: surface matchup context if present (non-breaking)
    try:
        tonight = []
        if bool(r.get("Opp_DefWeak", False)):
            tonight.append("Weak Defense")
        _gw = r.get("Goalie_Weak", None)
        try:
            if _gw is not None and float(_gw) >= 65:
                tonight.append("Weak Goalie")
        except Exception:
            pass
        _ppm = r.get("PP_Matchup", None)
        try:
            if _ppm is not None and float(_ppm) >= 60:
                tonight.append("PP Matchup")
        except Exception:
            pass
        st.markdown(f"**TONIGHT:** {' • '.join(tonight) if tonight else '—'}")
    except Exception:
        st.markdown("**TONIGHT:** —")
def _calc_market_map(market: str) -> dict:
    """
    Maps calculator market -> relevant df columns.
    Returns dict with keys: line_col, odds_col, p_model_col, ev_col, conf_col, matrix_col, green_col, ev_icon_col
    """
    m = (market or "").strip().lower()
    if m.startswith("point"):
        return dict(
            line_col="Points_Line",
            odds_col="Points_Odds_Over",
            p_model_col="Points_p_model_over",
            modelpct_col="Points_Model%",
            evpct_col="Points_EV%",
            conf_col="Conf_Points",
            matrix_col="Matrix_Points",
            green_col="Green_Points",
            ev_icon_col="Plays_EV_Points",
        )
    if m.startswith("sog"):
        return dict(
            line_col="SOG_Line",
            odds_col="SOG_Odds_Over",
            p_model_col="SOG_p_model_over",
            modelpct_col="SOG_Model%",
            evpct_col="SOG_EV%",
            conf_col="Conf_SOG",
            matrix_col="Matrix_SOG",
            green_col="Green_SOG",
            ev_icon_col="Plays_EV_SOG",
        )
    if m.startswith("assist"):
        return dict(
            line_col="Assists_Line",
            odds_col="Assists_Odds_Over",
            p_model_col="Assists_p_model_over",
            modelpct_col="Assists_Model%",
            evpct_col="Assists_EV%",
            conf_col="Conf_Assists",
            matrix_col="Matrix_Assists",
            green_col="Green_Assists",
            ev_icon_col="Plays_EV_Assists",
        )
    # Goal / ATG
    return dict(
        line_col="Goal_Line",
        odds_col="Goal_Odds_Over",
        p_model_col="ATG_p_model_over",
        modelpct_col="ATG_Model%",
        evpct_col="ATG_EV%",
        conf_col="Conf_Goal",
        matrix_col="Matrix_Goal",
        green_col="Green_Goal",
        ev_icon_col="Plays_EV_ATG",
    )


def build_ladder_alerts(
    df_in: pd.DataFrame,
    market: str = "SOG",
    min_line: float = 3.5,
    min_ev: float = 8.0,
    min_model_pct: float = 12.0,
    top_k: int = 6,
    start_from_baseline: bool = True,
) -> pd.DataFrame:
    """Scan Top-K BDL alt lines and return ladder alerts.

    Uses schema from odds_ev_bdl.py:
      - Lines/Odds:  BDL_{M}_Line_{i}, BDL_{M}_Odds_{i}, BDL_{M}_Book_{i}
      - Model prob:  {M}_p_model_over_{i} (0-1) or {M}_Model%_{i} (0-100)
      - EV:          {M}_EVpct_over_{i} (pct) or {M}_EV%_{i} (pct)

    UX behavior:
      - If start_from_baseline=True (default), we treat the player's "baseline" as {M}_Line
        (fallback: BDL_{M}_Line, fallback: min available BDL line) and **only show rungs
        at/above that baseline**, ordered from baseline upward.
      - This prevents the table from feeling like it's "starting at the top".
    """
    if df_in is None or df_in.empty:
        return pd.DataFrame(columns=["Player","Team","Game","Market","Alt#","Line","Odds","Book","Model%","EV%","Rung","Why"])

    M = str(market).strip()
    df0 = df_in

    def _num(v):
        try:
            if v is None:
                return None
            if isinstance(v, str) and not v.strip():
                return None
            x = float(v)
            if math.isnan(x):
                return None
            return x
        except Exception:
            return None

    # A short "why" string so you can see what is driving the ladder ranking.
    def _why(r):
        parts = []
        # Common
        if "Opp_DefWeak" in df0.columns:
            odv = _num(r.get("Opp_DefWeak"))
            if odv is not None:
                parts.append(f"DefWeak {odv:.0f}")
        if f"{M}_mu" in df0.columns:
            mu = _num(r.get(f"{M}_mu"))
            if mu is not None:
                parts.append(f"μ {mu:.2f}")
        # Extra ladder proof (only if present)
        if "v2_defense_vulnerability" in df0.columns:
            dv = _num(r.get("v2_defense_vulnerability"))
            if dv is not None:
                parts.append(f"DefV {dv:.0f}")
        if "opp_5v5_SlotSA60" in df0.columns:
            sv = _num(r.get("opp_5v5_SlotSA60"))
            # If we had to fill neutral (50) league-wide, don't spam the UI with it.
            if sv is not None and abs(float(sv) - 50.0) > 0.01:
                parts.append(f"SlotSA60 {sv:.2f}")
        # Only the full-team 5v5 feed share may be called a 5v5 share.
        sh = None
        if "Player_5v5_SOG_Share" in df0.columns:
            sh = _num(r.get("Player_5v5_SOG_Share"))
        if sh is not None:
            parts.append(f"5v5Share {sh:.1f}%")
        elif "Player_SOG_Share_Proxy" in df0.columns:
            proxy_share = _num(r.get("Player_SOG_Share_Proxy"))
            if proxy_share is not None:
                parts.append(f"Slate SOG proxy {proxy_share:.1f}%")

        # Market-specific
        if M == "SOG":
            for c, lab in [("Med10_SOG","Med10"), ("Avg5_SOG","Avg5"), ("ShotIntent_Pct","SI%"), ("TOI_Pct_Game","TOI%")]:
                if c in df0.columns:
                    v = _num(r.get(c))
                    if v is not None:
                        parts.append(f"{lab} {v:.1f}")
        elif M == "Points":
            for c, lab in [("P10_total","P10"), ("A10_total","A10"), ("G10_total","G10"), ("TOI_Pct_Game","TOI%")]:
                if c in df0.columns:
                    v = _num(r.get(c))
                    if v is not None:
                        parts.append(f"{lab} {v:.0f}")
        elif M == "Assists":
            for c, lab in [("A10_total","A10"), ("iXA%","iXA%"), ("TOI_Pct_Game","TOI%")]:
                if c in df0.columns:
                    v = _num(r.get(c))
                    if v is not None:
                        parts.append(f"{lab} {v:.1f}")
        elif M == "Goal":
            for c, lab in [("G10_total","G10"), ("iXG%","iXG%"), ("Goalie_Weak","GWeak")]:
                if c in df0.columns:
                    v = _num(r.get(c))
                    if v is not None:
                        parts.append(f"{lab} {v:.1f}")
        return " | ".join(parts)

    rows = []
    K = max(1, int(top_k))
    for _, r in df0.iterrows():
        player = str(r.get("Player","") or "").strip()
        if not player:
            continue
        game = str(r.get("Game","") or "").strip()
        team = str(r.get("Team","") or "").strip()

        # Baseline line (mainline) for anchoring
        base = None
        if f"{M}_Line" in df0.columns:
            base = _num(r.get(f"{M}_Line"))
        if base is None and f"BDL_{M}_Line" in df0.columns:
            base = _num(r.get(f"BDL_{M}_Line"))
        if base is None:
            # fallback: minimum available alt line
            mins = []
            for i in range(1, K + 1):
                lc = f"BDL_{M}_Line_{i}"
                if lc not in df0.columns:
                    break
                lv = _num(r.get(lc))
                if lv is not None:
                    mins.append(float(lv))
            if mins:
                base = min(mins)

        for i in range(1, K + 1):
            lc = f"BDL_{M}_Line_{i}"
            if lc not in df0.columns:
                break  # no more ladder cols

            line = _num(r.get(lc))
            if line is None:
                continue

            # Anchor: start at baseline, not at the sky
            if start_from_baseline and base is not None and float(line) < float(base):
                continue

            if float(line) < float(min_line):
                continue

            odds = _num(r.get(f"BDL_{M}_Odds_{i}"))
            book = str(r.get(f"BDL_{M}_Book_{i}", "") or "").strip()

            # model prob
            p = _num(r.get(f"{M}_p_model_over_{i}"))
            if p is None:
                mp = _num(r.get(f"{M}_Model%_{i}"))
                if mp is not None:
                    p = float(mp) / 100.0
            if p is None:
                continue

            model_pct = float(p) * 100.0
            if model_pct < float(min_model_pct):
                continue

            # EV
            ev = _num(r.get(f"{M}_EVpct_over_{i}"))
            if ev is None:
                ev = _num(r.get(f"{M}_EV%_{i}"))
            if ev is not None and float(ev) < float(min_ev):
                continue

            rung = None
            if base is not None:
                rung = float(line) - float(base)

            rows.append({
                "Player": player,
                "Team": team,
                "Game": game,
                "Market": M,
                "Alt#": i,
                "Line": float(line),
                "Odds": (None if odds is None else float(odds)),
                "Book": book,
                "Model%": round(model_pct, 1),
                "EV%": (None if ev is None else round(float(ev), 1)),
                "Rung": (None if rung is None else round(float(rung), 1)),
                "Why": _why(r),
                "DefV": (None if _num(r.get("v2_defense_vulnerability")) is None else round(float(_num(r.get("v2_defense_vulnerability"))), 1)),
                "SlotSA60": (None if _num(r.get("opp_5v5_SlotSA60")) is None or abs(float(_num(r.get("opp_5v5_SlotSA60"))) - 50.0) <= 0.01 else round(float(_num(r.get("opp_5v5_SlotSA60"))), 2)),
                "5v5Share%": (
                    None
                    if _num(r.get("Player_5v5_SOG_Share")) is None
                    else round(float(_num(r.get("Player_5v5_SOG_Share"))), 1)
                ),
                "OppSOG_L10": (None if _num(r.get("Opp_SOG_Against_L10")) is None else round(float(_num(r.get("Opp_SOG_Against_L10"))), 2)),
                "OppSOG_L50": (None if _num(r.get("Opp_SOG_Against_L50")) is None else round(float(_num(r.get("Opp_SOG_Against_L50"))), 2)),

            })

    out = pd.DataFrame(rows)
    if not out.empty:
        # Show baseline-up ladders first, then best EV/model within each rung.
        sort_cols = ["Rung","EV%","Model%","Line"]
        for c in sort_cols:
            if c not in out.columns:
                sort_cols.remove(c)
        out = out.sort_values(sort_cols, ascending=[True, False, False, True][:len(sort_cols)], na_position="last")
    return out


def warlord_call(ev_pct: float, kelly: float) -> tuple[str, str, str]:
    """
    Returns (label, emoji, why) based on EV% and Kelly%.
    Tune thresholds to taste.
    """
    k = max(0.0, float(kelly)) * 100.0
    e = float(ev_pct)

    if e >= 12 and k >= 6:
        return ("PRESS THE ATTACK", "⚔️", "Big price edge + strong sizing support")
    if e >= 8 and k >= 4:
        return ("STRONG EDGE", "🔥", "Good EV + meaningful sizing support")
    if e >= 5 and k >= 2:
        return ("PLAYABLE", "✅", "Positive EV; size it responsibly")
    if e >= 0:
        return ("SMALL EDGE / PRICE CHECK", "🟡", "Edge is thin; consider smaller stake or pass")
    return ("PASS", "🛑", "Negative EV at this price")

# -------------------------
# Number formatting helpers
# -------------------------

def _icon_is_money(v) -> bool:
    """
    Treat either the literal icon "💰" OR boolean-ish values as +EV.
    This keeps compatibility whether the tracker writes icons or True/False.
    """
    try:
        if isinstance(v, bool):
            return v
        if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v)):
            return float(v) >= 1.0
        s = str(v).strip()
        if s == "💰":
            return True
        return s.lower() in ("true", "1", "yes", "y", "t")
    except Exception:
        return False

def _col_bool(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(False, index=df.index)
    if df[col].dtype == bool:
        return df[col].fillna(False)
    return df[col].astype(str).str.strip().str.lower().isin(["true","1","yes","y","t","🟢"])

def apply_market_filters(
    df_in: pd.DataFrame,
    f: dict,
    green_col: str,
    ev_icon_col: str,
    conf_col: str | None = None,
    matrix_col: str | None = None,
    lock_col: str = "LOCK",
) -> pd.DataFrame:
    df = df_in.copy()

    if conf_col and conf_col in df.columns:
        df = df[pd.to_numeric(df[conf_col], errors="coerce").fillna(0) >= float(f.get("min_conf", 0))]

    if f.get("hide_reds") and matrix_col and matrix_col in df.columns:
        df = df[~df[matrix_col].astype(str).str.lower().str.contains("red", na=False)]


    if f.get("greens_only"):
        # Prefer explicit boolean green flag if present; otherwise fall back to Matrix=Green
        if green_col in df.columns:
            df = df[_col_bool(df, green_col)]
        else:
            # Fallbacks: common legacy names or matrix color
            alt_cols = [c for c in ("Green_A", "Green", "IsGreen", "Is_Green") if c in df.columns]
            if alt_cols:
                df = df[_col_bool(df, alt_cols[0])]
            elif matrix_col and matrix_col in df.columns:
                df = df[df[matrix_col].astype(str).str.strip().str.upper().isin(["GREEN", "🟢"])]
            else:
                # No green signal column available; do not filter everything away
                pass


    if f.get("ev_only"):
        if ev_icon_col in df.columns:
            df = df[df[ev_icon_col].astype(str).apply(_icon_is_money)]

    if f.get("locks_only"):
        if lock_col in df.columns:
            df = df[df[lock_col].astype(str).str.strip() == "🔒"]
        else:
            g = _col_bool(df, green_col)
            e = df[ev_icon_col].astype(str).apply(_icon_is_money) if ev_icon_col in df.columns else False
            df = df[g & e]

    if f.get("plays_first"):
        tmp = df.copy()
        tmp["_lock_sort"] = (tmp[lock_col].astype(str).str.strip() == "🔒").astype(int) if lock_col in tmp.columns else 0
        tmp["_ev_sort"] = tmp[ev_icon_col].astype(str).apply(_icon_is_money).astype(int) if ev_icon_col in tmp.columns else 0
        sort_cols = ["_lock_sort", "_ev_sort"]
        if conf_col and conf_col in tmp.columns:
            sort_cols.append(conf_col)
        tmp = tmp.sort_values(by=sort_cols, ascending=[False]*len(sort_cols), kind="mergesort")
        tmp = tmp.drop(columns=[c for c in ["_lock_sort","_ev_sort"] if c in tmp.columns])
        df = tmp

    return df

def _is_nan(x) -> bool:
    try:
        return x is None or (isinstance(x, float) and math.isnan(x))
    except Exception:
        return True
def snap_half(x):
    """Snap a numeric value to the nearest 0.5 (prop lines should look like 2.5, 3.0, etc.)."""
    try:
        if _is_nan(x):
            return np.nan
        v = float(x)
        return round(v * 2.0) / 2.0
    except Exception:
        return np.nan
def snap_int(x):
    """Cast odds to int-ish (American odds should be -110, +120, etc.)."""
    try:
        if _is_nan(x):
            return np.nan
        return int(round(float(x)))
    except Exception:
        return np.nan



# -------------------------
# UI helpers
# -------------------------
def _promote_call_cols(cols):
    order=[
        'SOG_Call','Points_Call','Assists_Call','ATG_Call',
        'Player','Team','Opp','Time','Game','Pos','Tier_Tag','🔥','💰',
    ]
    out=[]
    for c in order:
        if c in cols and c not in out:
            out.append(c)
    for c in cols:
        if c not in out:
            out.append(c)
    return out

COLUMN_WIDTHS = {
    # identity
    "Game": "small",
    "Time": "small",
    "Pos": "small",
    "Team": "small",
    "Opp": "small",
    "Player": "medium",

    # core decision columns
    "Matrix_Points": "small",
    "Matrix_SOG": "small",
    "Matrix_SOG_Route": "medium",
    "Matrix_Goal": "small",
    "Matrix_Assists": "small",

    "Conf_Points": "small",
    "Conf_SOG": "small",
    "Conf_Goal": "small",
    "Conf_Assists": "small",
    "Best_Conf": "small",

    # indicators
    "Green": "small",
    "GF_Gate_Badge": "small",
    "Tier_Tag": "small",
    "🔥": "small",
    "💰": "small",

    # drought
    "Drought_P": "small",
    "Drought_A": "small",
    "Drought_G": "small",
    "Drought_SOG": "small",
    "Best_Drought": "small",

    "SOG_Line": "small",
    "SOG_Book": "small",
    "SOG_Odds_Over": "small",
    "SOG_EVpct_over": "small",
    "SOG_Call": "medium",
    "SOG_p_model_over": "small",
    "SOG_p_imp_over": "small",
    "Plays_EV_SOG": "small",

    # EV / odds for other markets
    "Points_Line": "small",
    "Points_Book": "small",
    "Points_Odds_Over": "small",
    "Points_p_model_over": "small",
    "Points_p_imp_over": "small",
    "Points_EVpct_over": "small",
    "Points_Call": "medium",
    "Plays_EV_Points": "small",

    "Goal_Line": "small",
    "Goal_Book": "small",
    "Goal_Odds_Over": "small",
    "Goal_p_model_over": "small",
    "Goal_p_imp_over": "small",
    "Goal_EVpct_over": "small",
    "Plays_EV_Goal": "small",

    "Goal_Line": "small",
    "Goal_Book": "small",
    "Goal_Odds_Over": "small",
    "ATG_p_model_over": "small",
    "ATG_p_imp_over": "small",
    "ATG_EVpct_over": "small",
    "ATG_Call": "medium",
    "Plays_EV_ATG": "small",

    "Assists_Line": "small",
    "Assists_Book": "small",
    "Assists_Odds_Over": "small",
    "Assists_p_model_over": "small",
    "Assists_p_imp_over": "small",
    "Assists_EVpct_over": "small",
    "Assists_Call": "medium",
    "Plays_EV_Assists": "small",


    # goalie / defense
    "Opp_Goalie": "medium",
    "Opp_GP": "small",
    "Opp_SV": "small",
    "Opp_GAA": "small",
    "Goalie_Weak": "small",
    "Opp_DefWeak": "small",
    "Opp_SA_Avg_L10": "small",
    "Opp_GA_Avg_L10": "small",

    # misc
    "Line": "small",
    "Odds": "small",
    "Result": "small",
    "Markets": "medium",
    "EV_Signal": "medium",
    "LOCK": "small",
}


# Column tooltips (market engines & key signals)
COLUMN_HELP = {
    "Pregame_xG_L5_per_game": "Expected goals per game across the player's last five completed games. The xG attack route requires 0.50 (0.55 earns xG+). The StarScore/drought route has no recent-xG requirement.",
    "Goal_Profile": "Rounded Goal confidence: 82% individual xG rank plus 18% TOI rank. In the StarScore kit, 93+ upgrades Drought Strike to level II; it is not an entry gate.",
    "Goal_Attack": "Highest-ranked current-season Goal attack fired by this player's saved pregame stats. A blank means no attack fired.",
    "Goal_Attack_Record": "Goals/plays for the displayed attack level in the saved 2026-27 research sample. This is not tonight's probability.",
    "Goal_Attack_Sample_BE": "Mean posted-price break-even percentage in the selected attack's historical sample. Compare separately with today's price; this is not a predicted edge.",
    "Goal_All_Attacks": "Approved primary Goal families. Other qualified profiles and levels retain their exact records in Inspect; overlapping samples must not be added together.",
    "Goal_Crits": "Goal V3 Crit candidates use the approved 70%+ research record with at least 30 plays. S/A/B return grades are separate from the move label.",
    "Goal_Buffs": "Optional buffs use their exact named player-route parent. Each displayed record is that full combination, never a universal matchup record.",
    "Drought_PPP": "Consecutive completed games without a credited power-play point. Archived V1 Runic levels used this; Goal V2 Runic Barrage uses individual PP shots/60 instead.",
    # Assists
    "PP_PROOF": "PP Proof combines PP usage, observed assist production, and matchup. It is a heuristic, not an expected-assists model.",
    "iXA%": "Legacy name: percentile of observed assists (primary + secondary) among available skaters. The current MoneyPuck feed has no expected-assists field; totals also depend on games played.",
    "PP_iXA60": "Legacy name: (observed PP primary assists + 0.75 × secondary assists) per 60 PP minutes. Not expected assists. Rates are unstable with little PP time.",
    "PP_Points60": "Legacy involvement proxy: PP expected goals/60 + 0.85 × weighted observed PP assists/60. Not actual PP points or a predicted hit rate.",
    "PP_ActualPoints60": "Observed PP points per 60 PP minutes from MoneyPuck. Early-season samples are volatile.",
    "PP_TOI_min": "Season-total PP minutes used for per-60 rates. Under 10 minutes is a very small sample.",
    "PP_Role": "Estimated PP unit from season PP ice-time rank (top five / next five); not a confirmed game-night lineup.",
    "Exp_A_10": "Heuristic assist pace for 10 games: observed season assists per game with talent multipliers. Not expected assists from shot quality.",
    "Exp_A_10_Gap_Basis": "The season assist-pace baseline actually used to compute the A pace gap, before the final market-tier bonus.",
    "Reg_Gap_A10": "Assist baseline minus observed assists, both scaled to 10 games. Unavailable below five recorded games. This does not predict a rebound.",
    "PP_Matchup": "0–100 context blend of team PP expected offense and opponent PK expected goals allowed. Not a PPP hit probability.",
    # Points
    "Reg_Gap_P10": "Heuristic points gap comparing two 10-game paces. Unavailable below five recorded games; it is not a calibrated rebound signal.",
    "Conf_Points_Move": "Original Points score used by the frozen 2025–26 historical move rules. Conf_Points is the current talent-aware ranking score.",
    # SOG
    "Reg_Gap_S10": "SOG engine sweet spot: Reg_Gap_S10 in [2.6, 4.3] (EV+Green+Line≤2.5).",
    # Points (UI)
    "REG_LABEL": "Regression status label for Points (NO REG / BUILDING / READY).",
    "REG_PRESSURE": "Visual pressure meter from Reg_Gap_P10 (text bar). Pops when >=2.5.",
    "REG_DROUGHT": "🎰 Jackpot badge when Points engine is READY and Drought_P ≥ 2 (amplifier; not a gate).",
}
COLUMN_LABELS = {'GoalV2_Player_Log_L5_TOI_per_game': 'L5 TOI min/g', 'GoalV2_Player_Log_L10_Shooting_pct': 'L10 shooting %', 'GoalV2_Player_Log_L20_Goal_fraction_pct': 'L20 goal share %', 'GoalV2_Player_Rebuilt_Gap_G10': 'Saved goal-pace gap', 'GoalV2_L20_A': 'Assists L20', 'GoalV2_PP_SOG60': 'Individual PP SOG/60', 'GoalV2_i5v5_xG60': 'Individual5v5 xG/60'} | {
    "SOG_Attack": "SOG attack",
    "SOG_Fired_Profile_Routes": "Matching shot routes",
    "SOG_Profile_Player_Log_L5_TOI_per_game": "L5 TOI min/g",
    "SOG_Profile_Player_Log_L20_S_hit_pct": "3+ SOG games % (up to20)",
    "SOG_Profile_Player_Log_L20_G_hit_pct": "Goal games % (up to20)",
    "SOG_Profile_L20_S": "Shots (up to20 games)",
    "SOG_Profile_Drought_G": "Goal drought",
    "NHL_Opp_PK_Goal_drought": "Opp PP-goal allowed drought",
    "SOG_Buff": "SOG buff",
    "SOG_Move_Record": "Move record",
    "SOG_Move_Pct": "Move %",
    "SOG_Sample_BE_Pct": "Move sample BE %",
    "Opp_PK_Seconds_Per_Opportunity": "Opp PK sec/opportunity",
    "Opp_PK_Duration_Source": "PK duration source",
    "Pregame_xG_L5_per_game": "L5 xG/game",
    "Goal_Profile": "Goal profile",
    "Goal_Attack": "Goal attack",
    "Goal_Attack_Record": "Attack record",
    "Goal_Attack_Sample_BE": "Attack sample BE %",
    "Goal_All_Attacks": "All Goal attacks",
    "Goal_Crits": "Goal crits",
    "Goal_Buffs": "All Goal buffs",
    "StarScore": "Star score",
    "TOI_Pct": "TOI rank %",
    "Drought_G": "Goal drought",
    "Drought_PPP": "PPP drought",
    "iXA%": "Observed assist rank %",
    "PP_iXA60": "Weighted PP assists/60",
    "PP_Points60": "PP involvement proxy/60",
    "PP_ActualPoints60": "Actual PP points/60",
    "Exp_A_10": "Assist pace heuristic/10",
    "Exp_A_10_Gap_Basis": "Assist gap basis/10",
    "Reg_Gap_A10": "Assist pace gap/10",
}
from points05_v6 import LABELS as POINTS05_V6_LABELS, TOOLTIPS as POINTS05_V6_TOOLTIPS
COLUMN_LABELS.update(POINTS05_V6_LABELS)
COLUMN_HELP.update(POINTS05_V6_TOOLTIPS)
from research_help import HELP as PLAIN_STAT_HELP, ALIASES as STAT_HELP_ALIASES, field_help as plain_stat_help
COLUMN_HELP.update(PLAIN_STAT_HELP)
COLUMN_HELP.update({field: plain_stat_help(field) for field in STAT_HELP_ALIASES if plain_stat_help(field)})

def build_column_config(df: pd.DataFrame, cols: list[str], *, fit_headers: bool = False) -> dict:
    cfg = {}

    for c in cols:
        width = COLUMN_WIDTHS.get(c, "small")
        help_txt = plain_stat_help(c) or COLUMN_HELP.get(c)
        label = COLUMN_LABELS.get(c, c)
        if fit_headers:
            minimum = 160 if width == "medium" else 100
            width = max(minimum, min(320, 24 + 8 * len(label)))

        if c not in df.columns:
            cfg[c] = st.column_config.TextColumn(label=label, width=width, help=help_txt)
            continue

        if pd.api.types.is_numeric_dtype(df[c]):
            # Betting-friendly numeric formats
            if c.endswith("_Line") or c == "Line":
                cfg[c] = st.column_config.NumberColumn(label=label, width=width, format="%.1f", help=help_txt)
            elif c.endswith("_Odds_Over") or c == "Odds":
                cfg[c] = st.column_config.NumberColumn(label=label, width=width, format="%.0f", help=help_txt)
            elif c.endswith("_Model%") or c.endswith("_Imp%") or c.endswith("_EV%"):
                cfg[c] = st.column_config.NumberColumn(label=label, width=width, format="%.1f", help=help_txt)
            else:
                cfg[c] = st.column_config.NumberColumn(label=label, width=width, help=help_txt)
        else:
            cfg[c] = st.column_config.TextColumn(label=label, width=width, help=help_txt)

    return cfg


def _text_bar(value: float, vmin: float = 0.0, vmax: float = 8.0, width: int = 10) -> str:
    """Text-only progress bar for st.dataframe (emoji/blocks)."""
    try:
        v = float(value)
    except Exception:
        v = 0.0
    v = max(vmin, min(vmax, v))
    filled = int(round((v - vmin) / (vmax - vmin) * width)) if vmax > vmin else 0
    filled = max(0, min(width, filled))
    return ("█" * filled) + ("░" * (width - filled))



# -------------------------
# Safe getters
# -------------------------

def _to_float(x, default=0.0):
    try:
        if x is None:
            return default
        if isinstance(x, str):
            x = x.strip().replace('%', '')
            if x == "":
                return default
        return float(x)
    except Exception:
        return default

def _get(row, *keys, default=""):
    """Safe getter for dict-like rows (pandas Series or dict).

    Usage:
      _get(r, "A", "A_alt", default="")
    Returns first non-null value among keys, else default.
    """
    # pandas Series supports `get`, dict supports `get`
    for key in keys:
        try:
            v = row.get(key, None)
        except Exception:
            v = None
        # treat NaN as missing
        if v is None:
            continue
        try:
            # pandas NaN
            if isinstance(v, float) and v != v:
                continue
        except Exception:
            pass
        return v
    return default


def _get_num(row, key: str, default: float = 0.0) -> float:
    """Read a tracker number safely, including CSV cells stored as text."""
    value = _safe_float(_get(row, key, default=default), default=default)
    return default if value is None else float(value)

def _is_hot(reg_scored: str) -> bool:
    """Treat these as Hot regression tiers."""
    if not reg_scored:
        return False
    s = str(reg_scored).strip().lower()
    return s in ("hot", "due", "overdue", "very hot")


# -------------------------
# CONFIG
# -------------------------
OUTPUT_DIR = "output"
st.set_page_config(layout='wide', page_title="The Warlord's NHL Prop Tool")

def inject_warlord_css():
    import streamlit as st
    st.markdown("""
    <style>
      .wl-card{
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 16px;
        padding: 12px 14px;
        margin-bottom: 10px;
      }
      .wl-pill{
        display:inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        border: 1px solid rgba(255,255,255,0.12);
        font-size: 12px;
        font-weight: 800;
        letter-spacing: .2px;
      }

      /* market pills */
      .wl-purple{ background: rgba(168,85,247,0.14); border-color: rgba(168,85,247,0.35); } /* Assists */
      .wl-blue  { background: rgba(59,130,246,0.14);  border-color: rgba(59,130,246,0.35);} /* Points */
      .wl-orange{ background: rgba(34,197,94,0.14); border-color: rgba(34,197,94,0.35);} /* SOG (Jungle) */

      /* icon system (inline SVG) */
      .wl-ico{ display:inline-flex; align-items:center; justify-content:center; width:18px; height:18px; margin-right:6px; }
      .wl-ico svg{ width:18px; height:18px; display:block; }
      .wl-ico.wl-mono svg *{ fill: currentColor !important; stroke: none !important; }
.wl-ico.wl-keep svg *{ stroke: none !important; }
      .wl-ico.wl-goals{ color: rgba(239,68,68,0.95); }
      .wl-ico.wl-sog{ color: rgba(34,197,94,0.95); }
      .wl-ico.wl-points{ color: rgba(59,130,246,0.95); }
      .wl-ico.wl-assists{ color: rgba(168,85,247,0.95); }

      .wl-red   { background: rgba(239,68,68,0.14);  border-color: rgba(239,68,68,0.35);}  /* Goals */

      /* accent stripe */
      .wl-accent-purple{ background: rgba(168,85,247,0.18); border-left: 5px solid #a855f7; }
      .wl-accent-blue{ background: rgba(59,130,246,0.18); border-left: 5px solid #3b82f6; }
      .wl-accent-orange{ background: rgba(34,197,94,0.18); border-left: 5px solid #22c55e; }
      .wl-accent-red{ background: rgba(239,68,68,0.18); border-left: 5px solid #ef4444; }
    </style>
    """, unsafe_allow_html=True)

def _fmt_hms(delta_seconds: int) -> str:
    delta_seconds = max(0, int(delta_seconds))
    h = delta_seconds // 3600
    m = (delta_seconds % 3600) // 60
    s = delta_seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"

def render_vengeance_banner():
    """
    Top-of-app theme banner:
      - Pre-slate: countdown + "Vengeance is coming"
      - Live: "Clock strikes vengeance" + "Cook the books" + elapsed
      - Post: manual "Slate Complete" -> countdown to next strike
    Timezone: America/Chicago (per user).
    """
    import streamlit as st
    from datetime import datetime, timedelta
    try:
        from zoneinfo import ZoneInfo
        tz = ZoneInfo("America/Chicago")
    except Exception:
        tz = None  # fallback: naive

    now = datetime.now(tz) if tz else datetime.now()

    presets = {
        "Weeknight Main (6:00 PM CT)": (18, 0),
        "Weeknight Alt (6:30 PM CT)": (18, 30),
        "Weeknight Late (7:00 PM CT)": (19, 0),
        "Weekend Early (11:30 AM CT)": (11, 30),
        "Weekend Midday (12:30 PM CT)": (12, 30),
        "Custom…": None,
    }

    # Default preset heuristics
    if "vengeance_preset" not in st.session_state:
        dow = now.weekday()  # 0=Mon
        st.session_state.vengeance_preset = "Weeknight Main (6:00 PM CT)" if dow < 5 else "Weekend Early (11:30 AM CT)"
    if "vengeance_custom_h" not in st.session_state:
        st.session_state.vengeance_custom_h = 18
    if "vengeance_custom_m" not in st.session_state:
        st.session_state.vengeance_custom_m = 0
    if "vengeance_completed_for" not in st.session_state:
        st.session_state.vengeance_completed_for = ""  # key like YYYY-MM-DD@HH:MM

    with st.expander("Strike settings", expanded=False):
        st.caption("Auto-refresh is off. Use the clock button to update the banner; Run / Refresh slate updates the odds.")
        # Controls row (compact)
        c1, c2, c3, c4 = st.columns([2.2, 1.1, 1.1, 1.1], gap="small")
        with c1:
            st.session_state.vengeance_preset = st.selectbox(
                "Tonight's strike",
                list(presets.keys()),
                index=list(presets.keys()).index(st.session_state.vengeance_preset) if st.session_state.vengeance_preset in presets else 0,
                label_visibility="collapsed",
            )
        # Determine target hour/minute
        if st.session_state.vengeance_preset == "Custom…":
            with c2:
                st.session_state.vengeance_custom_h = st.number_input("Hr", min_value=0, max_value=23, value=int(st.session_state.vengeance_custom_h), step=1, label_visibility="collapsed")
            with c3:
                st.session_state.vengeance_custom_m = st.number_input("Min", min_value=0, max_value=59, value=int(st.session_state.vengeance_custom_m), step=1, label_visibility="collapsed")
            target_h, target_m = int(st.session_state.vengeance_custom_h), int(st.session_state.vengeance_custom_m)
        else:
            hm = presets.get(st.session_state.vengeance_preset) or (18, 0)
            target_h, target_m = hm
            with c2:
                st.markdown(f"<span class='vengeance-pill'>Strike: {target_h%12 or 12}:{target_m:02d} {'PM' if target_h>=12 else 'AM'} CT</span>", unsafe_allow_html=True)
            with c3:
                st.markdown(f"<span class='vengeance-pill'>TZ: CT</span>", unsafe_allow_html=True)

        with c4:
            if st.button("🔄", help="Refresh the clock"):
                st.rerun()

    # Research mode: no timed server reruns while cards are being inspected.
    # Keep button events scoped to the banner; update the clock on interaction.
    @st.fragment
    def _render_clock():
        clock_now = datetime.now(tz) if tz else datetime.now()
        strike_dt = clock_now.replace(hour=target_h, minute=target_m, second=0, microsecond=0)
        strike_key = f"{strike_dt.date().isoformat()}@{target_h:02d}:{target_m:02d}"
        is_completed = st.session_state.vengeance_completed_for == strike_key

        if clock_now < strike_dt:
            state = "pre"
            big_timer = _fmt_hms(math.ceil((strike_dt - clock_now).total_seconds()))
            kicker = head = "VENGEANCE IS COMING"
            sub = f"Clock strikes at {target_h%12 or 12}:{target_m:02d} {'PM' if target_h>=12 else 'AM'} CT"
            right_timer = f"STRIKES IN {big_timer}"
            pill, wrap_class, action_line = "MODELS: ARMING", "vengeance-wrap vengeance-pre", "Sharpening the blades…"
        elif not is_completed:
            state = "live"
            kicker, head = "THE CLOCK STRIKES VENGEANCE", "COOK THE BOOKS."
            sub = "Slate is live — build the board."
            right_timer = f"LIVE {_fmt_hms((clock_now - strike_dt).total_seconds())}"
            pill, wrap_class, action_line = "LEDGER: RECORDING", "vengeance-wrap vengeance-live", "Punish the lines."
        else:
            state = "post"
            next_dt = strike_dt + timedelta(days=1)
            kicker, head = "VENGEANCE HAS BEEN SERVED", "TALLY THE DAMAGE."
            sub = f"Next strike at {next_dt.hour%12 or 12}:{next_dt.minute:02d} {'PM' if next_dt.hour>=12 else 'AM'} CT"
            right_timer = f"NEXT {_fmt_hms(math.ceil((next_dt - clock_now).total_seconds()))}"
            pill, wrap_class, action_line = "REVIEW: ACTIVE", "vengeance-wrap vengeance-post", "Post-mortem underway."

        from warlord_header import render_header
        st.html(render_header(
            state=state, timer=right_timer.split(" ")[-1],
            strike_label=sub, status=kicker,
        ))

        if state == "live":
            b1, b2 = st.columns([1, 5])
            with b1:
                if st.button("✅ Slate Complete", help="Ends the live state until the next strike time"):
                    st.session_state.vengeance_completed_for = strike_key
                    st.rerun()
            with b2:
                st.caption("Live until you mark it complete. Keeps the vibe right even when real slate end-times vary.")

    _render_clock()








# -------------------------------------------------------------------
# Safety: ensure rich "Why it fires" renderer exists (prevents NameError
# if a partial merge / paste removed the function definition).
# -------------------------------------------------------------------
if "_render_why_it_fires_rich" not in globals():
    def _render_why_it_fires_rich(mkt: str, r, tags: str = "") -> None:
        """Fallback renderer: keeps the app running if rich renderer is missing."""
        mk = str(mkt or "").strip().upper()
        st.caption(f"{mk} — Why it fires")
        if tags:
            st.write(tags)
        # best-effort: print a few key fields
        try:
            for k in ("Player","Game","Pos","Conf_Goal","Conf_Points","Conf_SOG","Conf_Assists",
                      "Matrix_Goal","Matrix_Points","Matrix_SOG","Matrix_Assists",
                      "Goal_Line","Goal_Line","SOG_Line","Points_Line","Assists_Line",
                      "Avg5_SOG","Med10_SOG","ShotIntent","ShotIntent_Pct","opp_5v5_xGA60","Goalie_Weak"):
                if k in getattr(r, "keys", lambda: [])():
                    v = r.get(k, None)
                    if v not in (None, "", np.nan):
                        st.caption(f"{k}: {v}")
        except Exception:
            pass




# =========================
# Ledger helpers (append-only bet tracking)
# =========================
UNIT_VALUE_USD = 50.0   # 1u = $50 (user-defined)
MAX_STAKE_U = 3.0       # cap per play

# CSV headers (append-only)
BETSLIP_HEADERS = [
    'bet_id','date','datetime_placed','game','player','market','line','odds_taken','book','stake_u',
    'earned_green','ev_flag','lock_flag','conf','matrix','model_pct','imp_pct','ev_pct','tier','proof_count','why_tags',
    'opp','opp_goalie','notes'
]

BET_EVENTS_HEADERS = [
    'bet_id','event_type','event_datetime','event_period','event_game_minute','units_net','source','event_notes'
]


def inject_vengeance_css() -> None:
    """Inject Vengeance banner CSS (idempotent)."""
    import streamlit as st
    st.markdown("""<style>
/* -------------------------
         VENGEANCE BANNER
         ------------------------- */
      .vengeance-wrap{
        color: rgba(255,255,255,0.96);
        text-shadow: 0 1px 2px rgba(0,0,0,0.55);
        border-radius: 18px;
        padding: 14px 16px;
        border: 1px solid rgba(255,255,255,0.12);
        box-shadow: 0 8px 22px rgba(0,0,0,0.28);
        margin: 10px 0 14px 0;
      }
      .vengeance-pre{
        background: radial-gradient(1200px 120px at 10% 0%, rgba(255,255,255,0.14), rgba(0,0,0,0.0)),
                    linear-gradient(90deg, rgba(25,25,25,0.95), rgba(45,18,18,0.92));
      }
      .vengeance-live{
        background: radial-gradient(900px 140px at 15% 0%, rgba(255,255,255,0.16), rgba(0,0,0,0.0)),
                    linear-gradient(90deg, rgba(80,0,0,0.95), rgba(20,10,10,0.92));
        animation: vengeancePulse 1.6s ease-in-out infinite;
      }
      .vengeance-post{
        background: radial-gradient(1200px 120px at 10% 0%, rgba(255,255,255,0.10), rgba(0,0,0,0.0)),
                    linear-gradient(90deg, rgba(20,25,32,0.95), rgba(12,18,20,0.92));
      }
      @keyframes vengeancePulse{
        0%{ filter: brightness(1.00); transform: translateY(0px); }
        50%{ filter: brightness(1.08); transform: translateY(-1px); }
        100%{ filter: brightness(1.00); transform: translateY(0px); }
      }
      .vengeance-kicker{
        color: rgba(255,255,255,0.78);
        font-weight: 900;
        letter-spacing: 1.2px;
        font-size: 12px;
        opacity: 0.9;
        text-transform: uppercase;
      }
      .vengeance-head{
        color: rgba(255,255,255,0.98);
        font-weight: 950;
        letter-spacing: 0.6px;
        font-size: 26px;
        line-height: 1.05;
        margin-top: 2px;
      }
      .vengeance-sub{
        color: rgba(255,255,255,0.86);
        margin-top: 4px;
        font-size: 13px;
        opacity: 0.92;
      }
      .vengeance-timer{
        color: rgba(255,255,255,0.96);
        font-weight: 950;
        font-variant-numeric: tabular-nums;
        letter-spacing: 1px;
        font-size: 30px;
        text-align: right;
        line-height: 1.05;
      }
      .vengeance-pill{
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        border: 1px solid rgba(255,255,255,0.18);
        font-size: 12px;
        font-weight: 800;
        opacity: 0.95;
      }

    
</style>""", unsafe_allow_html=True)

inject_warlord_css()




# -----------------------------





# =========================

# =========================
# HELPERS
# =========================
def find_latest_tracker_csv(output_dir: str) -> str | None:
    files = glob.glob(os.path.join(output_dir, "tracker_*.csv"))
    files = [f for f in files if os.path.isfile(f)]
    if not files:
        return None
    files.sort(key=lambda x: os.path.getmtime(x), reverse=True)
    return files[0]
def to_bool_series(s: pd.Series) -> pd.Series:
    # Handles True/False, 1/0, "true"/"false", etc.
    if s is None:
        return pd.Series([False] * 0)
    return (
        s.astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes", "y", "t"])
    )
def safe_num(df: pd.DataFrame, col: str, default=0.0) -> pd.Series:
    if col not in df.columns:
        return pd.Series([default] * len(df), index=df.index)
    return pd.to_numeric(df[col], errors="coerce").fillna(default)



# -------------------------
# Signals-first helpers
# -------------------------
def _is_money(x) -> bool:
    return _icon_is_money(x)

def _fmt_ev_pct(x) -> str:
    try:
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return ""
        v = float(x)
        return f"{v:+.1f}%"
    except Exception:
        return ""
def build_markets_pills(row) -> str:
    pills = []
    for key, label in [
        ("Matrix_Points", "PTS"),
        ("Matrix_SOG", "SOG"),
        ("Matrix_Goal", "G"),
        ("Matrix_Assists", "A"),
    ]:
        v = str(row.get(key, "")).lower()
        if not v:
            continue
        if "green" in v:
            pills.append(f"🟢{label}")
        elif "yellow" in v:
            pills.append(f"🟡{label}")
        elif "red" in v:
            pills.append(f"🔴{label}")
        else:
            pills.append(f"⚪{label}")
    return " ".join(pills)
def build_ev_signal(green_bool, money_icon, ev_pct) -> str:
    g = bool(green_bool) if green_bool is not None else False
    m = _is_money(money_icon)
    icons = ("🟢" if g else "") + ("💰" if m else "")
    evs = _fmt_ev_pct(ev_pct)
    if icons and evs:
        return f"{icons} {evs}"
    if icons:
        return icons
    return evs
def build_lock_badge(green_bool, money_icon) -> str:
    g = bool(green_bool) if green_bool is not None else False
    m = _is_money(money_icon)
    return "🔒" if (g and m) else ""
def board_best_market_ev(row) -> tuple[str, str]:
    bm = str(row.get("Best_Market", "")).strip().lower()
    mapping = [
        ("point", "Green_Points", "Plays_EV_Points", "Points_EV%"),
        ("sog", "Green_SOG", "Plays_EV_SOG", "SOG_EV%"),
        ("goal", "Green_Goal", "Plays_EV_ATG", "ATG_EV%"),
        ("assist", "Green_Assists", "Plays_EV_Assists", "Assists_EV%"),
    ]
    for token, gcol, ecol, pcol in mapping:
        if token and token in bm:
            g = row.get(gcol, False)
            e = row.get(ecol, "")
            p = row.get(pcol, None)
            return build_ev_signal(g, e, p), build_lock_badge(g, e)
    return "", ""
def safe_str(df: pd.DataFrame, col: str, default="") -> pd.Series:
    if col not in df.columns:
        return pd.Series([default] * len(df), index=df.index)
    return df[col].fillna(default).astype(str)


def column_or(df: pd.DataFrame, col: str, default=0) -> pd.Series:
    """Keep optional tracker fields aligned with the rows when absent."""
    if col in df.columns:
        return df[col]
    return pd.Series(default, index=df.index)


def assist_dagger_mask(df: pd.DataFrame) -> pd.Series:
    """Use one diagnostic dagger gate on Assists and Dagger Lab."""
    proof = to_bool_series(column_or(df, "Assist_PP_Proof", False))
    count = safe_num(df, "Assist_ProofCount", 0)
    score = safe_num(df, "Assist_Dagger", 0)
    tier = column_or(df, "PP_Tier", "").fillna("").astype(str).str.upper()
    return proof | (count >= 4) | (score >= 82) | (tier.isin(["A", "B"]) & (count >= 3) & (score >= 60))


def style_df(df: pd.DataFrame, cols: list[str]) -> "pd.io.formats.style.Styler":
    # Market color pill (Ninja Turtles palette)
    mkt_bg = {
        "ASSISTS": "#a855f7",   # purple
        "A": "#a855f7",
        "POINTS": "#0b1b3a",    # dark blue
        "PTS": "#0b1b3a",
        "SOG": "#22c55e",       # green
        "SHOTS": "#22c55e",
        "GOALS": "#ef4444",     # red
        "G": "#ef4444",
    }
    def _mkt_style(v):
        key = str(v).upper().strip()
        bg = mkt_bg.get(key, "")
        if not bg:
            return ""
        return f"background-color: {bg}; color: white; font-weight: 700;"

    # --- Pandas Styler REQUIRES unique index + unique columns ---
    cols = [c for c in dict.fromkeys(cols) if c in df.columns]

    view = df.loc[:, cols].copy().reset_index(drop=True)

    if view.columns.duplicated().any():
        view = view.loc[:, ~view.columns.duplicated()].copy()

    def matrix_style(v):
        s = str(v).strip().lower()
        if s == "green":
            return "background-color:#1f7a1f;color:white;font-weight:700;"
        if s == "yellow":
            return "background-color:#b38f00;color:white;font-weight:700;"
        if s == "red":
            return "background-color:#8b1a1a;color:white;font-weight:700;"
        return ""

    def heat_style(v):
        s = str(v).strip().upper()
        if s == "HOT":
            return "background-color:#b30000;color:white;font-weight:700;"
        if s == "WARM":
            return "background-color:#e67300;color:white;font-weight:700;"
        if s == "COOL":
            return "background-color:#1f5aa6;color:white;font-weight:700;"
        return ""

    def _conf_style_for(thr_green: float):
        # Per-market confidence thresholds (UI only):
        #   Points: 70+ green
        #   SOG:    67+ green (handled by the shared display-only helper)
        #   Assists:80+ green
        #   Goals:  93+ green on the current-season player profile scale
        # Yellow = (green - 10). Red otherwise.
        try:
            tg = float(thr_green)
        except Exception:
            tg = 80.0
        ty = tg - 10.0
        def _style(v):
            try:
                x = float(v)
            except Exception:
                return ""
            if x >= tg:
                return "background-color:#1f7a1f;color:white;font-weight:700;"
            if x >= ty:
                return "background-color:#b38f00;color:white;font-weight:700;"
            return "background-color:#8b1a1a;color:white;font-weight:700;"
        return _style


    def ev_style(v):
        try:
            x = float(v)
        except Exception:
            return ""
        if x >= 10:
            return "background-color:#1f7a1f;color:white;font-weight:700;"
        if x >= 5:
            return "background-color:#b38f00;color:white;font-weight:700;"
        if x < 0:
            return "background-color:#8b1a1a;color:white;font-weight:700;"
        return ""

    def ev_signal_style(v):
        s = str(v)
        if not s or s.strip() == "":
            return ""
        if "%" in s:
            return "background-color: rgba(0, 180, 0, 0.20);color: #0b4f0b;font-weight: 700;"
        return ""

    def play_ev_style(v):
        return "background-color:#1f7a1f;color:white;font-weight:700;" if str(v).strip() == "💰" else ""

    def weak_style(v):
        try:
            x = float(v)
        except Exception:
            return ""
        if x >= 75:
            return "background-color:#b30000;color:white;font-weight:700;"
        return ""

    sty = view.style

    if "EV_Signal" in view.columns:
        sty = sty.map(ev_signal_style, subset=["EV_Signal"])

    for c in ["Matrix_Points", "Matrix_SOG", "Matrix_Assists", "Matrix_Goal"]:
        if c in view.columns:
            sty = sty.map(matrix_style, subset=[c])

    for c in ["Reg_Heat_P", "Reg_Heat_S", "Reg_Heat_G", "Reg_Heat_A"]:
        if c in view.columns:
            sty = sty.map(heat_style, subset=[c])

    # Per-market Conf coloring (keeps each market's own green threshold)
    conf_thr = {
        "Conf_Points": 70,
        "Conf_Assists": 80,
        "Conf_Goal": 93,
        "Best_Conf": 80,
    }
    for c, thr in conf_thr.items():
        if c in view.columns:
            sty = sty.map(_conf_style_for(thr), subset=[c])

    if "Conf_SOG" in view.columns:
        sty = sty.map(sog_confidence_style, subset=["Conf_SOG"])

    for c in [c for c in view.columns if c.endswith("EVpct_over")]:
        sty = sty.map(ev_style, subset=[c])

    # 🗡️ Dagger highlight
    def dagger_tag_style(v):
        return "background-color:#5a00b3;color:white;font-weight:800;" if str(v).strip() == "🗡️" else ""

    def dagger_score_style(v):
        try:
            x = float(v)
        except Exception:
            return ""
        if x >= 65:
            return "background-color:#1f7a1f;color:white;font-weight:800;"
        if x >= 55:
            return "background-color:#b38f00;color:white;font-weight:800;"
        return ""

    if "🗡️" in view.columns:
        sty = sty.map(dagger_tag_style, subset=["🗡️"])
    if "Assist_Dagger" in view.columns:
        sty = sty.map(dagger_score_style, subset=["Assist_Dagger"])

    for c in [c for c in view.columns if c.startswith("Plays_EV_")]:
        sty = sty.map(play_ev_style, subset=[c])

    for c in ["Goalie_Weak", "Opp_DefWeak"]:
        if c in view.columns:
            sty = sty.map(weak_style, subset=[c])

    fmt2_cols = [
        "Exp_A_10", "Reg_Gap_A10",
        "Exp_P_10", "Reg_Gap_P10",
        "Exp_G_10", "Reg_Gap_G10",
        "Exp_S_10", "Reg_Gap_S10",
        "TalentMult", "TOI_per_game",
        "Opp_SV", "Opp_GAA",
    ]

    fmt1_cols = [
        "iXA%", "iXG%",
        "Goalie_Weak", "Opp_DefWeak","L10_P","L10_A","L10_G","L10_SOG",
        "TOI_Pct", "StarScore","Med10_SOG","ShotIntent","Avg5_SOG","Drought_SOG",
        "ShotIntent_Pct","Drought_A","Drought_P","Drought_G",
        "v2_player_stability",
        "team_5v5_SF60_pct",
        "team_5v5_xGF60_pct",
    ]

    format_dict = {}
    for c in fmt2_cols:
        if c in view.columns:
            format_dict[c] = "{:.2f}"
    for c in fmt1_cols:
        if c in view.columns:
            format_dict[c] = "{:.1f}"

    for c in view.columns:
        if c.endswith("_Line") or c in ("Line",):
            format_dict.setdefault(c, "{:.1f}")

    for c in view.columns:
        if c.endswith("_Odds_Over") or c in ("Odds",):
            format_dict.setdefault(c, "{:.0f}")

    for c in view.columns:
        if c.endswith("_p_model_over") or c.endswith("_p_imp_over"):
            format_dict.setdefault(c, "{:.1%}")

    if format_dict:
        def _number_formatter(pattern):
            def render(value):
                try:
                    number = float(value)
                    if math.isfinite(number):
                        return pattern.format(number)
                except (TypeError, ValueError):
                    pass
                return "" if pd.isna(value) else str(value)
            return render
        sty = sty.format({col: _number_formatter(pattern) for col, pattern in format_dict.items()}, na_rep="")
    if "Market" in view.columns:
        sty = sty.map(_mkt_style, subset=["Market"])


    return sty

def add_ui_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # Preserve an existing 💰 column from the tracker (some trackers provide 💰 directly)
    _money_existing = out['💰'].copy() if '💰' in out.columns else None

    # Ensure these exist
    if "Play_Tag" not in out.columns:
        out["Play_Tag"] = ""
    if "Plays_Points" not in out.columns:
        out["Plays_Points"] = False

    plays_points = to_bool_series(out["Plays_Points"]) if "Plays_Points" in out.columns else pd.Series(False, index=out.index)

    # Fire indicator
    out["🔥"] = plays_points.map(lambda x: "🔥" if x else "")

    # 💰 EV indicator (any market): show when Plays_EV_* is true
    ev_cols = [
        "Plays_EV_SOG", "Plays_EV_Points", "Plays_EV_Goal", "Plays_EV_ATG", "Plays_EV_Assists",
    ]
    ev_any = pd.Series(False, index=out.index)
    for c in ev_cols:
        if c in out.columns:
            ev_any = ev_any | to_bool_series(out[c])
    out["💰"] = ev_any.map(lambda x: "💰" if bool(x) else "")

    # If no Plays_EV_* columns existed but the tracker already had 💰, keep it.
    if _money_existing is not None:
        have_ev_cols = any((c in out.columns) for c in [
            "Plays_EV_SOG", "Plays_EV_Points", "Plays_EV_Goal", "Plays_EV_ATG", "Plays_EV_Assists"
        ])
        if not have_ev_cols:
            out["💰"] = _money_existing

    return out
def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    # -------------------------
    # Tier alias (schema drift guard)
    # -------------------------
    if "Tier_Tag" not in df.columns:
        if "Tier" in df.columns:
            df["Tier_Tag"] = df["Tier"]
        elif "Talent_Tier" in df.columns:
            df["Tier_Tag"] = df["Talent_Tier"]
        else:
            df["Tier_Tag"] = ""

    # --- SNAP BETTING LINES AFTER df EXISTS (fix NameError) ---
    def snap_half_down_sog(x):
        try:
            if x is None:
                return x
            v = float(x)
            snapped = round(v * 2.0) / 2.0
            if abs(snapped - round(snapped)) < 1e-6:
                return max(0.5, snapped - 0.5)
            return snapped
        except Exception:
            return x

    for _c in [c for c in df.columns if c.endswith('_Line') or c == 'Line']:
        if _c == 'SOG_Line':
            df[_c] = df[_c].apply(snap_half_down_sog)
        else:
            df[_c] = df[_c].apply(snap_half)

    df.columns = [c.strip() for c in df.columns]

    # Add local game time (for table + matchup filter)
    if "StartTimeUTC" in df.columns or "StartTimeLocal" in df.columns:
        df["Time"] = [start_time_text(row.get("StartTimeUTC"), row.get("StartTimeLocal"))
                      for row in df.to_dict("records")]

    return df
def filter_common(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    st.sidebar.subheader("Filters")

    if page in {"⚔️ Warlords of the Night", "⚒ Forge", "Scout Board", "🔥 Hot Players", "Points", "Assists", "SOG", "GOALS (0.5)", "Power Play"}:
        slots = frame_slots(out)
        labels = slot_options(slots)
        selected = st.sidebar.multiselect(
            "Start times (CT)", list(labels), format_func=labels.get,
            key="board_start_slots", placeholder="All start times",
            help="Choose one or several puck-drop times. Applies to the board, cards and tracker; clear to show all. The Chosen has its own filters.",
        )
        if selected:
            out = out.loc[slots.isin(selected)].copy()
            st.sidebar.caption(f"{out['Game'].nunique() if 'Game' in out else 0} games at selected start times")

    # Search player
    q = st.sidebar.text_input("Search player", value="").strip().lower()
    if q:
        out = out[safe_str(out, "Player").str.lower().str.contains(q, na=False)]

    # Team filter
    if "Team" in out.columns:
        teams = sorted([t for t in out["Team"].dropna().astype(str).unique().tolist() if t.strip()])
        sel_teams = st.sidebar.multiselect("Team", teams, default=[])
        if sel_teams:
            out = out[out["Team"].astype(str).isin(sel_teams)]
    # Matchup filter (show time when available)
    if "Game" in out.columns:
        games = [g for g in out["Game"].dropna().astype(str).unique().tolist() if g.strip()]

        if "Time" in out.columns:
            # Build label -> game mapping like "7:00 PM — DAL@STL"
            tmp = out[["Game", "Time"]].copy()
            tmp["Time"] = tmp["Time"].astype(str).fillna("")
            # Prefer earliest time per game if duplicates exist
            best = (
                tmp.sort_values(["Game", "Time"])
                .drop_duplicates(subset=["Game"], keep="first")
                .set_index("Game")["Time"]
                .to_dict()
            )

            labels = []
            for g in games:
                t = best.get(g, "")
                label = f"{t} — {g}" if t else g
                labels.append(label)

            labels = sorted(labels, key=lambda x: x.split("—")[-1].strip())
            sel_labels = st.sidebar.multiselect("Matchup", labels, default=[])

            if sel_labels:
                sel_games = [lab.split("—")[-1].strip() for lab in sel_labels]
                out = out[out["Game"].astype(str).isin(sel_games)]
        else:
            games = sorted(games)
            sel_games = st.sidebar.multiselect("Matchup", games, default=[])
            if sel_games:
                out = out[out["Game"].astype(str).isin(sel_games)]
    # Only flagged plays
    only_fire = st.sidebar.checkbox("Only 🔥 plays", value=False) if page not in {"🔥 Hot Players", "⚒ Forge"} else False
    if only_fire and "🔥" in out.columns:
        out = out[out["🔥"] == "🔥"]

    return out
def sort_board(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["_bc"] = safe_num(out, "Best_Conf", 0)
    out["_gw"] = safe_num(out, "Goalie_Weak", 50)
    out["_dw"] = safe_num(out, "Opp_DefWeak", 50)
    out = out.sort_values(["_bc", "_gw", "_dw"], ascending=[False, False, False]).drop(columns=["_bc", "_gw", "_dw"], errors="ignore")
    return out
def show_games_times(df: pd.DataFrame):
    if "Game" not in df.columns:
        return

    have_local = "StartTimeLocal" in df.columns
    have_utc = "StartTimeUTC" in df.columns
    if not (have_local or have_utc):
        return

    tmp = df.copy()
    tmp["Game"] = tmp["Game"].astype(str).fillna("").str.strip()
    tmp = tmp[tmp["Game"] != ""]

    if have_local:
        tmp["StartTimeLocal"] = tmp["StartTimeLocal"].astype(str).fillna("").str.strip()
    if have_utc:
        tmp["StartTimeUTC"] = tmp["StartTimeUTC"].astype(str).fillna("").str.strip()

    def first_nonempty(series: pd.Series) -> str:
        for v in series.tolist():
            if isinstance(v, str) and v.strip():
                return v.strip()
        return ""

    agg = {"Game": "first"}
    if have_local:
        agg["StartTimeLocal"] = first_nonempty
    if have_utc:
        agg["StartTimeUTC"] = first_nonempty

    g = tmp.groupby("Game", as_index=False).agg(agg)

    if have_utc:
        g = g.sort_values("StartTimeUTC")
    elif have_local:
        g = g.sort_values("StartTimeLocal")

    st.subheader("Games & Start Times")
    st.dataframe(with_matchup_times(g), width="stretch", hide_index=True)


# ---------------------------------
# Smash Plays gating (strict)
# conf/matrix + EV% + (Drought>=2 OR Regression hot/gap)
# ---------------------------------
THR_CONF_DEFAULT = 70
THR_EV_DEFAULT = 0.0
THR_DROUGHT_DEFAULT = 0
THR_REG_GAP_DEFAULT = 0.0   # Reg_Gap_*10
THR_REG_HEAT_DEFAULT = 0.0  # Reg_Heat_*10

# HARD Board Auth Gate (do NOT override with UI sliders)
HARD_BOARD_DROUGHT_GATE = 2  # must be >=2 games drought
HARD_BOARD_HEAT_LEVELS = ("HOT", "DUE", "OVERDUE")  # at least HOT

# --- Market engines (data-verified Feb 2026) ---
POINTS_ENGINE_REG_GAP = 2.5  # Reg_Gap_P10
SOG_ENGINE_LINE_MAX = 2.5
SOG_ENGINE_REG_GAP_MIN = 2.6
SOG_ENGINE_REG_GAP_MAX = 4.3
ASSISTS_ENGINE_LINE = 0.5

def _truthy(v) -> bool:
    s = str(v).strip().lower()
    return s in ("1","true","t","yes","y","💰","✅")


def _num(v, default=0.0):
    try:
        if v is None:
            return float(default)
        if isinstance(v, str) and v.strip() == "":
            return float(default)
        return float(v)
    except Exception:
        return float(default)

def _get_first(row, *cols, default=""):
    for c in cols:
        try:
            if c in row and pd.notna(row.get(c)):
                return row.get(c)
        except Exception:
            continue
    return default

def _is_matrix_green(matrix_str: str) -> bool:
    """STRICT: accept only fully-green matrix values."""
    s = str(matrix_str or "").strip()
    if not s:
        return False
    return (s == "🟢") or (s.upper() == "GREEN")

def _bundle_for_market(row, market_key: str) -> dict:
    """Normalize column naming differences across tracker versions."""
    mk = str(market_key).lower().strip()

    def _first_num(*keys, default=0.0):
        return _num(_get_first(row, *keys, default=default))

    def _first_str(*keys, default=""):
        return str(_get_first(row, *keys, default=default) or "")

    # helper: compute EV% from model prob + american odds if not already provided
    def _ev_from_model_odds(model_pct: float, odds_amer: float) -> float:
        try:
            p = float(model_pct) / 100.0
            o = float(odds_amer)
            if p <= 0 or p >= 1 or o == 0:
                return 0.0
            if o > 0:
                b = o / 100.0
            else:
                b = 100.0 / abs(o)
            ev = p * b - (1 - p) * 1.0  # profit expectation per $1 risk
            return float(ev * 100.0)
        except Exception:
            return 0.0

    if mk in ("sog", "shots"):
        label = "SOG"
        conf = _first_num("Conf_SOG", "Conf_Shots", default=0)
        matrix = _first_str("Matrix_SOG", "Matrix_Shots", default="")
        # tracker variants: SOG_EVpct_over (preferred), SOG_EV%, EV_SOG
        ev = _first_num("SOG_EV%", "SOG_EVpct_over", "EV_SOG", default=0)
        model = _first_num("SOG_Model%", "Model%_SOG", "Model_SOG", default=0)
        odds = _first_num("SOG_Odds_Over", "Odds_SOG", "Odds_Amer_SOG", default=0)
        if ev == 0 and model and odds:
            ev = _ev_from_model_odds(model, odds)
        return {
            "label": label,
            "conf": conf,
            "matrix": matrix,
            "ev": ev,
            "model": model,
            "odds": odds,
            "line": _first_num("SOG_Line", "Line_SOG", default=0),
            "drought": _first_num("Drought_S", "Drought_SOG", default=0),
            # tracker variants: Reg_Gap_S10 or Reg_Gap_S, heat: Reg_Heat_S
            "reg_gap": _first_num("Reg_Gap_S10", "Reg_Gap_S", default=0),
            "reg_heat": _first_str("Reg_Heat_S", default=""),
            # U / mu variants (you called this the "U")
            "mu": _first_num("SOG_mu", "MU_SOG", "U_SOG", "U", "MU", default=0),
            "share_5v5": _first_num("5v5_Share", "Share_5v5", "ShotShare_5v5", default=0),
            "lsa10": _first_num("L10_Team_SA", "L10SA", "TeamSA10", "LSA10", default=0),
            "plays_ev": _truthy(_get_first(row, "Plays_EV_SOG", "Plays_EV_Shots", "Plays_EV_S", default=False)),
            "env_hdca": _first_num("opp_5v5_HDCA60", default=0),
            "opp_gaa": _first_num("Opp_GAA", default=0),
            "opp_sv": _first_num("Opp_SV", default=0),

        }

    if mk in ("assists", "a"):
        label = "ASSISTS"
        conf = _first_num("Conf_Assists", "Conf_A", default=0)
        matrix = _first_str("Matrix_Assists", "Matrix_A", default="")
        ev = _first_num("Assists_EV%", "Assists_EVpct_over", "A_EV%", "EV_Assists", default=0)
        model = _first_num("Assists_Model%", "Model%_Assists", default=0)
        odds = _first_num("Assists_Odds_Over", "Odds_Assists", default=0)
        if ev == 0 and model and odds:
            ev = _ev_from_model_odds(model, odds)
        return {
            "label": label,
            "conf": conf,
            "matrix": matrix,
            "ev": ev,
            "model": model,
            "odds": odds,
            "line": _first_num("Assists_Line", "Line_Assists", default=0),
            "ppixa": _first_num("PP_iXA60", "PP_iXA_60", default=0),
            "ppshare": _first_num("PP_TeamShare_pct", "PP_TeamShare%", default=0),
            "xga": _first_num("opp_5v5_xGA60", default=0),
            "goalie_weak": _first_num("Goalie_Weak", default=0),
            "opp_sv": _first_num("Opp_SV", default=0),
            "drought": _first_num("Drought_A", "Drought_Assists", default=0),
            "reg_gap": _first_num("Reg_Gap_A10", "Reg_Gap_A", default=0),
            "reg_heat": _first_str("Reg_Heat_A", default=""),
            "mu": _first_num("Assists_mu", "MU_Assists", "U_Assists", "U", "MU", default=0),
            "share_5v5": _first_num("5v5_Share", "Share_5v5", default=0),
            "lsa10": _first_num("L10_Team_SA", "L10SA", "TeamSA10", default=0),
            "plays_ev": _truthy(_get_first(row, "Plays_EV_Assists", "Plays_EV_A", default=False)),
            "pp_proof": int(_truthy(_get_first(row, "Assist_PP_Proof", default=False))),
            "env_hdca": _first_num("opp_5v5_HDCA60", default=0),
            "opp_gaa": _first_num("Opp_GAA", default=0),
            "opp_sv": _first_num("Opp_SV", default=0),

        }

    if mk in ("points", "pts", "p"):
        label = "POINTS"
        conf = _first_num("Conf_Points", "Conf_P", default=0)
        matrix = _first_str("Matrix_Points", "Matrix_P", default="")
        ev = _first_num("Points_EV%", "Points_EVpct_over", "P_EV%", "EV_Points", default=0)
        model = _first_num("Points_Model%", "Model%_Points", default=0)
        odds = _first_num("Points_Odds_Over", "Odds_Points", default=0)
        if ev == 0 and model and odds:
            ev = _ev_from_model_odds(model, odds)
        return {
            "label": label,
            "conf": conf,
            "matrix": matrix,
            "ev": ev,
            "model": model,
            "odds": odds,
            "line": _first_num("Points_Line", "Line_Points", default=0),
            "l10_rate": _first_num("L10_Rate_Points", default=0),
            "l10_diff": _first_num("L10_Diff_Points", default=0),
            "xga": _first_num("opp_5v5_xGA60", default=0),
            "hdca": _first_num("opp_5v5_HDCA60", default=0),
            "drought": _first_num("Drought_P", "Drought_Points", default=0),
            "reg_gap": _first_num("Reg_Gap_P10", "Reg_Gap_P", default=0),
            "reg_heat": _first_str("Reg_Heat_P", default=""),
            "mu": _first_num("Points_mu", "MU_Points", "U_Points", "U", "MU", default=0),
            "share_5v5": _first_num("5v5_Share", "Share_5v5", default=0),
            "lsa10": _first_num("L10_Team_SA", "L10SA", "TeamSA10", default=0),
            "plays_ev": _truthy(_get_first(row, "Plays_EV_Points", "Plays_EV_P", default=False)),
            "env_hdca": _first_num("opp_5v5_HDCA60", default=0),
            "opp_gaa": _first_num("Opp_GAA", default=0),
            "opp_sv": _first_num("Opp_SV", default=0),

        }

    if mk in ("goals", "goal", "g"):
        label = "GOALS"
        conf = _first_num("Conf_Points", "Conf_P", default=0)
        matrix = _first_str("Matrix_Goal", "Matrix_Goals", "Matrix_G", default="")
        ev = _first_num("Goal_EV%", "Goal_EVpct_over", "Goals_EVpct_over", "G_EV%", "EV_Goal", "EV_Goals", default=0)
        model = _first_num("Goal_Model%", "Goals_Model%", "Model%_Goal", "Model%_Goals", default=0)
        odds = _first_num("Goal_Odds_Over", "Goal_Odds", "Goals_Odds_Over", "Odds_Goal", "Odds_Goals", "Odds", "Odds_Amer", default=0)
        if ev == 0 and model and odds:
            ev = _ev_from_model_odds(model, odds)
        return {
            "label": label,
            "conf": conf,
            "matrix": matrix,
            "ev": ev,
            "model": model,
            "odds": odds,
            "line": _first_num("Goal_Line","Goals_Line","Goal_Line","Line_Goal","Line_Goals", default=0),
            "avg5_sog": _first_num("Avg5_SOG", "Avg5_Shots", default=0),
            "shotintent": _first_num("ShotIntent", default=0),
            "shotintent_pct": _first_num("ShotIntent_Pct", default=0),
            "xga": _first_num("opp_5v5_xGA60", default=0),
            "drought": _first_num("Drought_G", "Drought_Goal", "Drought_Goals", default=0),
            "reg_gap": _first_num("Reg_Gap_G10", "Reg_Gap_G", default=0),
            "reg_heat": _first_str("Reg_Heat_G", default=""),
            "mu": _first_num("Goals_mu", "MU_Goal", "MU_Goals", "U_Goal", "U_Goals", "U", "MU", default=0),
            "share_5v5": _first_num("5v5_Share", "Share_5v5", default=0),
            "lsa10": _first_num("L10_Team_SA", "L10SA", "TeamSA10", default=0),
        }

    # fallback
    return {
        "label": str(market_key).upper(),
        "conf": 0.0,
        "matrix": "",
        "ev": 0.0,
        "model": 0.0,
        "odds": 0.0,
        "line": 0.0,
        "drought": 0.0,
        "reg_gap": 0.0,
        "reg_heat": "",
        "mu": 0.0,
        "share_5v5": 0.0,
        "lsa10": 0.0,
    }


def _passes_smash(b: dict, thr_conf: int, thr_ev: float, thr_drought: int, thr_gap: float, thr_heat: float) -> bool:
    """HARD Board gate:
    - CONF must pass
    - MATRIX must be green (strict)
    - EV must pass
    - AND (Drought OR Regression) must pass
    """
    # CONF (hard)
    try:
        conf = int(float(b.get("conf", 0) or 0))
    except Exception:
        conf = 0
    if conf < int(thr_conf):
        return False

    # MATRIX (hard, strict green)
    matrix = str(b.get("matrix", "") or "").strip()
    if not _is_matrix_green(matrix):
        return False

    # EV (hard)
    try:
        ev = float(b.get("ev", 0.0) or 0.0)
    except Exception:
        ev = 0.0
    if ev < float(thr_ev):
        return False

    # SECONDARY: Drought OR Regression Heat (tight gate)
    # Rule: player must satisfy ONE of:
    #   - drought >= thr_drought
    #   - reg_heat in {HOT, DUE, OVERDUE} (enabled when thr_heat >= 1)
    try:
        drought = int(float(b.get("drought", 0) or 0))
    except Exception:
        drought = 0

    reg_heat = str(b.get("reg_heat", "") or "").strip().upper()
    heat_ok = reg_heat in HARD_BOARD_HEAT_LEVELS

    drought_ok = drought >= int(HARD_BOARD_DROUGHT_GATE)
    heat_pass = heat_ok  # at least HOT

    return drought_ok or heat_pass


def _passes_engine(b: dict) -> bool:
    """Market-pure Valhalla gates (IGNORE EV everywhere).

    These gates are intentionally strict. Anything not listed here is display-only.
    """
    label = str(b.get("label", "") or "").upper().strip()

    # MATRIX (hard for all Valhalla gates)
    if not _is_matrix_green(str(b.get("matrix", "") or "").strip()):
        return False

    # -------------------------
    # ASSISTS (0.5)
    # -------------------------
    if label == "ASSISTS":
        line = _num(b.get("line", 0), 0)
        conf = _num(b.get("conf", 0), 0)
        if abs(line - 0.5) > 1e-6:
            return False
        if conf < 80:
            return False
        return True

    # -------------------------
    # POINTS (0.5)
    # -------------------------
    if label == "POINTS":
        line = _num(b.get("line", 0), 0)
        if abs(line - 0.5) > 1e-6:
            return False

        # Reg-valid (your tested definition)
        heat = str(b.get("reg_heat", "") or "").strip().upper()
        heat_ok = heat in ("HOT", "DUE", "OVERDUE")
        gap_ok = _num(b.get("reg_gap", 0), 0) >= 2.5
        drt_ok = _num(b.get("drought", 0), 0) >= 2

        # Conf is supportive, but we keep a floor for Valhalla quality
        conf = _num(b.get("conf", 0), 0)
        if conf < 70:
            return False

        return bool(heat_ok or gap_ok or drt_ok)

    # -------------------------
    # GOALS (0.5)
    # -------------------------
    if label in ("GOALS","GOAL","ATG"):
        line = _num(b.get("line", 0), 0)
        conf = _num(b.get("conf", 0), 0)
        if abs(line - 0.5) > 1e-6:
            return False
        if conf < 84:
            return False
        return True

    # -------------------------
    # SOG (<=2.5) — keep conservative
    # -------------------------
    if label == "SOG":
        line = _num(b.get("line", 0), 0)
        if line > 2.5:
            return False
        # keep the proven sweet spot as the structural driver
        rg = _num(b.get("reg_gap", 0), 0)
        if not (float(SOG_ENGINE_REG_GAP_MIN) <= rg <= float(SOG_ENGINE_REG_GAP_MAX)):
            return False
        return True

    return False



def select_all_market_rows(row, thr_conf: int, thr_ev: float, thr_drought: int, thr_gap: float, thr_heat: float) -> list[dict]:
    """Return ALL market bundles that pass the hard gate (multi-market allowed).

    Ranking is DPS-first (AdjWin shrunk by n), then DPS n, then odds nudge.
    EV is NOT used for ordering (may still exist as a filter elsewhere).
    """
    cands = [
        _bundle_for_market(row, "sog"),
        _bundle_for_market(row, "assists"),
        _bundle_for_market(row, "points"),
        _bundle_for_market(row, "goal"),
    ]
    elig = [c for c in cands if _passes_engine(c)]

    # attach best DPS proc (presentation only)
    for b in elig:
        p = _probe_best_proc(str(b.get("label","") or "").upper().strip(), row)
        if p:
            b["dps_title"] = p["title"]
            b["dps_win"] = p["win"]
            b["dps_n"] = p["n"]
            b["dps_adj"] = p["adj"]
        else:
            b["dps_title"] = ""
            b["dps_win"] = 0.0
            b["dps_n"] = 0
            b["dps_adj"] = 0.0

    # sort strongest first (DPS AdjWin, then n, then odds (less-favorite / higher odds wins ties))
    elig.sort(
        key=lambda x: (
            float(x.get("dps_adj", 0.0) or 0.0),
            int(x.get("dps_n", 0) or 0),
            float(x.get("odds", 0.0) or 0.0),
        ),
        reverse=True,
    )
    return elig

def select_best_market_row(row, thr_conf: int, thr_ev: float, thr_drought: int, thr_gap: float, thr_heat: float):
    cands = [
        _bundle_for_market(row, "sog"),
        _bundle_for_market(row, "assists"),
        _bundle_for_market(row, "points"),
        _bundle_for_market(row, "goal"),
    ]
    elig = [c for c in cands if _passes_engine(c)]
    if not elig:
        return None
    elig.sort(key=lambda x: (x["ev"], x["conf"], x["model"]), reverse=True)
    return elig[0]

def _flames_from_heat(heat: str) -> str:
    h = str(heat or "").strip().upper()
    if h in ("OVERDUE", "BONKERS", "NUCLEAR"):
        return "🔥🔥🔥"
    if h in ("HOT", "DUE"):
        return "🔥🔥"
    return ""

def _engine_badge(mkt: str, r: dict) -> str:
    """Return an engine badge (✅ENG) if the market-specific engine criteria are met."""
    mk = str(mkt or "").strip().upper()
    try:
        if mk == "ASSISTS":
            ev_ok = _truthy(r.get("Plays_EV_Assists", False))
            line = float(r.get("Assists_Line", 0) or 0)
            mx = _is_matrix_green(str(r.get("Matrix_Assists", "") or ""))
            pp = _truthy(r.get("Assist_PP_Proof", False))
            return "✅ENG" if (ev_ok and mx and abs(line - 0.5) < 1e-6 and pp) else ""

        if mk == "POINTS":
            ev_ok = _truthy(r.get("Plays_EV_Points", False))
            line = float(r.get("Points_Line", 0) or 0)
            mx = _is_matrix_green(str(r.get("Matrix_Points", "") or ""))
            rg = _num(r.get("Reg_Gap_P10", 0), 0.0)
            return "✅ENG" if (ev_ok and mx and abs(line - 0.5) < 1e-6 and rg >= POINTS_ENGINE_REG_GAP) else ""

        if mk == "SOG":
            ev_ok = _truthy(r.get("Plays_EV_SOG", False))
            line = _num(r.get("SOG_Line", 0), 0.0)
            mx = _is_matrix_green(str(r.get("Matrix_SOG", "") or ""))
            rg = _num(r.get("Reg_Gap_S10", 0), 0.0)
            in_band = (rg >= SOG_ENGINE_REG_GAP_MIN) and (rg <= SOG_ENGINE_REG_GAP_MAX)
            return "✅ENG" if (ev_ok and mx and line <= SOG_ENGINE_LINE_MAX and in_band) else ""
    except Exception:
        return ""
    return ""







def show_table(df: pd.DataFrame, cols: list[str], title: str):
    st.subheader(title)

    # Styler requires unique index + columns; filtering a df can preserve a non-unique index.
    # Also de-dupe the requested column list (some views may accidentally include repeats).
    df = df.copy().reset_index(drop=True)
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated()].copy()
    df = _sort_slate_rows(df, globals().get("slate_sort", "Top ranked"),
                          globals().get("slate_start_by_game", {}))
    df = with_matchup_times(df, globals().get("df"))

    # de-dupe requested cols while preserving order
    cols = list(dict.fromkeys(cols))

    # Ensure Time column is displayed right next to Game (if available)
    if "Game" in cols and "Time" in df.columns:
        if "Time" not in cols:
            gi = cols.index("Game")
            cols.insert(gi + 1, "Time")
        else:
            gi = cols.index("Game")
            ti = cols.index("Time")
            if abs(ti - gi) != 1:
                cols.pop(ti)
                gi = cols.index("Game")
                cols.insert(gi + 1, "Time")


    existing = [c for c in cols if c in df.columns]
    missing = [c for c in cols if c not in df.columns]

    if missing:
        with st.expander(f"Unavailable tracker columns ({len(missing)})"):
            st.caption("This tracker does not contain these fields. Affected cells and moves remain unavailable.")
            st.write(missing)

    styled = style_df(df, existing)

    # ✅ Option A: keeps your Styler colors
    st.dataframe(
        styled,
        width="stretch",
        height=560,
        hide_index=True,
        column_config=build_column_config(df, existing, fit_headers=True),
    )


# =========================
# APP
# =========================
# Navigation
page = st.sidebar.radio(
    "Page",
    ["⚔️ Warlords of the Night", "⚒ Forge", "SSQ 2.0 Picks", "Scout Board", "🔥 Hot Players", "Points", "Assists", "SOG", "GOALS (0.5)", "Power Play", "✓ My Played picks", "📣 Tail list", "📊 Results", "🧪 Dagger Lab", "🪜 Ladder Alerts", "Guide", "Ledger", "Raw CSV", "📟 Calculator", "🧾 Log Bet"],
    index=0,
    format_func=lambda x: {
        "Points": "Points (🛡️ Tank)",
        "Assists": "Assists (🪄 Support)",
        "SOG": "SOG (🌿 Jungle)",
        "GOALS (0.5)": "GOALS (0.5) (⚔️ Carry)",
    }.get(x, x)
)

if page == "SSQ 2.0 Picks":
    from ssq_board import render as render_ssq_picks
    render_ssq_picks()
    st.stop()

inject_vengeance_css()
if page == "⚒ Forge":
    _forge_slot = st.container()
else:
    render_vengeance_banner()
from prop_update_notes import render as render_prop_update_notes

# -------------------------
# Data source (no more forced uploads)
# -------------------------
# Optional manual upload (still supported)
uploaded = st.sidebar.file_uploader("Upload tracker CSV (optional)", type=["csv"], key="uploader_tracker_csv_sidebar")


def _owner_setting(name: str) -> str:
    """Read an owner-only setting without requiring a local secrets file."""
    value = os.getenv(name, "")
    if value:
        return value.strip()
    try:
        return str(st.secrets.get(name, "") or "").strip()
    except Exception:
        return ""


owner_password = _owner_setting("WARLORD_ADMIN_PASSWORD")
owner_entry = ""
with st.sidebar.expander("Owner controls"):
    if owner_password:
        owner_entry = st.text_input("Owner password", type="password", key="owner_password_entry")
    else:
        st.caption("Refresh and bet logging are locked until WARLORD_ADMIN_PASSWORD is configured.")
owner_access = bool(owner_password) and hmac.compare_digest(owner_entry, owner_password)
st.sidebar.caption(
    "Multi-book odds: connected" if _owner_setting("ODDS_API_KEY")
    else "Multi-book odds: add ODDS_API_KEY to this app's Secrets"
)


@st.cache_data(ttl=300, show_spinner=False)
def _refresh_card_returns():
    from card_return_store import sync_published
    return sync_published(Path(__file__).resolve().parent)


_card_return_status = _refresh_card_returns()
if page != "⚒ Forge":
    render_prop_update_notes(st)


@st.cache_data(ttl=300, show_spinner=False)
def _published_tracker_bytes() -> bytes | None:
    try:
        return fetch_tracker()
    except (OSError, ValueError):
        return None


@st.cache_data(ttl=300, show_spinner=False)
def _published_grade_manifest() -> list[tuple[str, str]]:
    try:
        return list_grade_files()
    except (OSError, ValueError):
        return []


@st.cache_data(ttl=600, show_spinner=False)
def _published_grade_bytes(name: str, sha: str) -> bytes | None:
    # sha is part of the cache key, so a corrected grade is fetched again.
    try:
        return fetch_grade_file(name)
    except (OSError, ValueError):
        return None


# Completed server-generated slates survive a deployment/reboot in the existing
# private database. Never store uploaded trackers or Played/ledger payloads here.
from slate_snapshot_store import (SnapshotStore,inspect_snapshot,restore_local,
                                  backup_completed)

@st.cache_data(ttl=60,show_spinner=False)
def _durable_tracker_snapshot(database_url):
    try:
        return SnapshotStore(database_url).latest(),True
    except Exception:
        return None,False

_snapshot_backup_url=_owner_setting("WARLORD_LEDGER_DATABASE_URL")
_snapshot_backup_status=None
_active_snapshot=None
_snapshot_source=None
if uploaded is None:
    durable,read_ok=(_durable_tracker_snapshot(_snapshot_backup_url)
                     if _snapshot_backup_url else (None,False))
    published=None
    try:
        raw=_published_tracker_bytes()
        if raw:published=inspect_snapshot(raw)
    except (OSError,ValueError,UnicodeError):
        pass
    try:
        _active_snapshot,_snapshot_source=restore_local(
            OUTPUT_DIR,durable=durable,published=published,
            extra_paths=(st.session_state.get("latest_path_override"),))
    except OSError:
        pass  # Read-only local disk must not hide an already generated board.
    if _active_snapshot is not None and _snapshot_backup_url:
        if durable is not None and _active_snapshot.sha==durable.sha:
            _snapshot_backup_status=dict(ok=True,info=durable.public_info(),message="Secure backup verified.")
        elif read_ok:
            # Rescue an existing completed local run immediately on the first
            # upgraded page load; avoid repeatedly writing it on every widget.
            _snapshot_backup_status=backup_completed(
                Path(OUTPUT_DIR)/"tracker_latest.csv",_snapshot_backup_url)
            if _snapshot_backup_status.get("ok"):_durable_tracker_snapshot.clear()
        else:
            _snapshot_backup_status=dict(ok=False,message="Secure backup is temporarily unavailable. Your local slate is still loaded; retry backup before rebooting.")

# Preferred stable path written by nhl_edge.py
latest_stable = os.path.join(OUTPUT_DIR, "tracker_latest.csv")
latest_path = latest_stable if os.path.exists(latest_stable) else find_latest_tracker_csv(OUTPUT_DIR)
# If we ran the model this session, prefer that exact path (prevents reverting to yesterday on rerun)
if "latest_path_override" in st.session_state:
    _p = st.session_state.get("latest_path_override")
    if _p and os.path.exists(str(_p)):
        try:
            override_tracker = Path(_p).read_bytes()
            stable_tracker = Path(latest_stable).read_bytes() if os.path.exists(latest_stable) else None
            if stable_tracker is None or inspect_snapshot(stable_tracker).rank <= inspect_snapshot(override_tracker).rank:
                latest_path = str(_p)
            else:
                st.session_state.pop("latest_path_override", None)
        except (OSError,ValueError):
            latest_path = latest_stable if os.path.exists(latest_stable) else str(_p)


# Quick-run inside Streamlit (works on Streamlit Cloud)
st.sidebar.markdown("---")
slate_date = st.sidebar.date_input("Slate date", value=datetime.now(ZoneInfo("America/Chicago")).date(), key="date_slate_date")
run_now = st.sidebar.button(
    "Run / Refresh slate",
    help="Owner only: runs nhl_edge.py for the selected date and loads the fresh tracker.",
    key="btn_run_refresh_slate",
    disabled=not owner_access,
)

st.sidebar.caption("PPP capture V2 · Dec 2 · new runs save hidden matching moves too.")

def _run_model_cached(d: date, code_stamp: float) -> str:
    # Import + reload so Streamlit Cloud picks up new engine code
    import importlib
    import pp_tracking
    importlib.reload(pp_tracking)
    if getattr(pp_tracking, 'CAPTURE_POLICY_VERSION', None) != 'pp-capture-all-matches-2026-12-02-v2':
        raise RuntimeError('PPP capture V2 has not loaded. Reboot the Streamlit app before running again.')
    import nhl_edge
    importlib.reload(nhl_edge)
    return str(nhl_edge.build_tracker(
        d, debug=False, api_key=_owner_setting("BALLDONTLIE_API_KEY"),
        odds_api_key=_owner_setting("ODDS_API_KEY"),
    ))

source = None
if uploaded is not None:
    if uploaded.size > 25 * 1024 * 1024:
        st.error("Tracker upload is over 25 MB. Use a daily tracker CSV.")
        st.stop()
    source = "upload"
    try:
        df = pd.read_csv(uploaded, low_memory=False)
    except Exception:
        st.error("That tracker CSV could not be read.")
        st.stop()
else:
    # If user presses run, generate fresh tracker.
    if run_now:
        with st.spinner("Running model…"):
            try:
                if latest_path and os.path.exists(str(latest_path)):
                    try:
                        st.session_state["blade_previous_slate"] = load_csv(str(latest_path)).copy()
                    except (OSError, ValueError, pd.errors.ParserError):
                        st.session_state.pop("blade_previous_slate", None)
                # Cache-buster: if nhl_edge.py changed, re-run the model
                try:
                    engine_path = os.path.join(os.path.dirname(__file__), 'nhl_edge.py') if '__file__' in globals() else 'nhl_edge.py'
                    code_stamp = os.path.getmtime(engine_path) if os.path.exists(engine_path) else 0.0
                except Exception:
                    code_stamp = 0.0
                latest_path = _run_model_cached(slate_date, code_stamp)
                st.session_state["latest_path_override"] = str(latest_path)
                # The model is complete before this write. A failed backup is
                # reported separately and never replaces the fresh board.
                _snapshot_backup_status=backup_completed(latest_path,_snapshot_backup_url)
                st.session_state['pregame_backup_receipt']=_snapshot_backup_status
                _active_snapshot=inspect_snapshot(Path(latest_path).read_bytes())
                _snapshot_source="fresh run"
                if _snapshot_backup_status.get("ok"):_durable_tracker_snapshot.clear()
                # A manual slate refresh must also recheck the live season
                # views and PP usage, whose display caches otherwise last 10-30m.
                st.cache_data.clear()
            except Exception as e:
                st.error(f"Model run failed: {e}")
                if latest_path is None or not os.path.isfile(str(latest_path)):
                    st.stop()
                st.warning("Refresh failed. Showing the last saved board; prices and "
                           "statistics retain their saved timestamps.")

    source = "latest"
    if latest_path is None or not os.path.exists(str(latest_path)):
        st.warning(
            "No live tracker is saved on this app instance. A reboot clears its local run. "
            "Enter the owner password, choose the slate date, and click Run / Refresh slate "
            "to pull current player props and odds."
        )
        st.stop()

    df = load_csv(str(latest_path))

if source=="latest" and _active_snapshot is not None:
    _snap_info=_active_snapshot.public_info()
    _snap_when=pd.to_datetime(_snap_info["built_at"],utc=True).tz_convert("America/Chicago")
    if _snapshot_backup_status and _snapshot_backup_status.get("ok"):
        st.caption(f"✓ Slate backed up securely · {_snap_info['date']} · generated {_snap_when:%I:%M %p} CT · survives reboot")
        _receipt=st.session_state.get('pregame_backup_receipt',{})
        _pregame=_receipt.get('pregame') if _receipt.get('info',{}).get('sha')==_snap_info['sha'] else None
        if _pregame and _pregame.get('ok'):
            st.caption(f"✓ Pregame archive saved · {len(_pregame['games'])} games · {_pregame['rows']} player rows · earlier games preserved")
    elif owner_access:
        st.warning((_snapshot_backup_status or {}).get("message") or
                   "This slate is loaded locally, but its secure backup is not confirmed. Save a backup before rebooting.")
        if st.button("Retry slate backup",key="retry_completed_slate_backup",
                     help="Saves the already generated tracker. Does not fetch odds or run the model."):
            _snapshot_backup_status=backup_completed(latest_path,_snapshot_backup_url)
            st.session_state['pregame_backup_receipt']=_snapshot_backup_status
            if _snapshot_backup_status.get("ok"):
                _durable_tracker_snapshot.clear()
                st.success("Slate backed up securely ✓ — no model rerun needed.")
            else:
                st.warning(_snapshot_backup_status["message"])

if df.empty or not {"Player", "Date"}.issubset(df.columns):
    st.error("The tracker has no player rows or is missing Player/Date columns.")
    st.stop()

# -------------------------
# FIX: Styler requires unique index + columns
# -------------------------
# 1) reset index (unique)
df = df.reset_index(drop=True)

# 2) de-dupe column names (keep first occurrence)
if df.columns.duplicated().any():
    dupes = df.columns[df.columns.duplicated()].tolist()
    st.warning(f"Duplicate columns detected and removed: {dupes}")
    df = df.loc[:, ~df.columns.duplicated()].copy()

_saved_integrity = None
if source == "latest" and "2026-12-17" <= str(df.iloc[0].get("Date"))[:10] < "2027-07-01":
    from tracker_integrity import render as render_tracker_integrity
    _saved_integrity = render_tracker_integrity(st, df)

# Goalie confirmations can arrive after the saved model run. Refresh the
# displayed status independently, but only for the same named goalie; a
# changed starter requires a new model run for the matchup inputs.
@st.cache_data(ttl=60, show_spinner=False)
def _current_goalie_reports(day: date) -> dict:
    try:
        from nhl_edge import fetch_dailyfaceoff_starters
        from goalie_reports import fetch_reports
        return fetch_reports(day, fetch_dailyfaceoff_starters)
    except Exception:
        return {}


changed_starters = set()
if source == "latest" and {"Date", "Opp", "Opp_Goalie", "Opp_Goalie_Status"}.issubset(df.columns):
    today_ct = datetime.now(ZoneInfo("America/Chicago")).date()
    if df["Date"].astype(str).eq(today_ct.isoformat()).any():
        live_goalies = _current_goalie_reports(today_ct)
        from goalie_reports import apply_live_reports
        df, confirmed_now, changed_starters = apply_live_reports(df, live_goalies, today_ct)
        if confirmed_now:
            st.caption(f"{confirmed_now} goalie confirmation(s) updated from DailyFaceoff / GoaliePost. "
                       "Saved matchup calculations still use the goalie from the model run.")
        if changed_starters:
            st.warning("A different goalie is now reported for "
                       + ", ".join(sorted(changed_starters))
                       + ". Run / Refresh slate to recalculate those matchups.")

# Older saved trackers may contain name-only quotes assigned to two different
# teammates with the same name. Keep those quotes off both player cards.
from odds_identity import withhold_ambiguous_player_odds
df = withhold_ambiguous_player_odds(df)

# Apply availability to every page, including uploaded and older tracker files.
# The engine also removes confirmed out players when creating a fresh tracker.
@st.cache_data(ttl=600, show_spinner=False)
def _live_slate_injuries(teams: tuple[str, ...], day: date) -> pd.DataFrame:
    from nhl_edge import fetch_espn_injuries_for_teams
    return fetch_espn_injuries_for_teams(set(teams), day)


if source == "latest":
    current_day = datetime.now(ZoneInfo("America/Chicago")).date()
    today_rows = df["Date"].astype(str).str[:10].eq(str(current_day))
    if today_rows.any():
        teams_today = tuple(sorted(df.loc[today_rows, "Team"].dropna().astype(str).unique()))
        live_reports = _live_slate_injuries(teams_today, current_day)
        df, newly_excluded = apply_live_injury_overlay(df, live_reports, current_day)
        if newly_excluded:
            st.warning(f"Live injury check removed {newly_excluded} newly unavailable player(s) from the saved slate.")

has_availability = "Injury_Status" in df.columns or "Available" in df.columns
unavailable = unavailable_mask(df)
if "Lineup_Status" in df.columns:
    unavailable = unavailable | df["Lineup_Status"].fillna("").astype(str).eq("Not dressed")
if unavailable.any():
    excluded = df.loc[unavailable, [c for c in ("Player", "Team", "Injury_Status", "Lineup_Status") if c in df.columns]]
    df = df.loc[~unavailable].copy().reset_index(drop=True)
    st.warning(f"Excluded {len(excluded)} unavailable player(s) from all boards and prop pages (Out/IR/Scratch/official lineup).")
    with st.expander("Excluded players"):
        st.dataframe(excluded, hide_index=True, use_container_width=True)
elif source == "latest" and not has_availability:
    st.warning("This saved tracker has no injury status fields. Refresh the slate before using its boards.")
if df.empty:
    st.warning("No available players remain in this tracker after the injury check.")
    st.stop()

if page == "⚒ Forge":
    with _forge_slot:
        if source != "latest":
            st.info("Forge uses the latest saved pregame tracker. Clear the upload to return to it.")
        else:
            from forge_live import render as render_forge_moves
            from forge_board import MARKETS
            _forge_frame = filter_common(df)
            _forge_market = st.sidebar.selectbox("Forge market", ["All props", *MARKETS])
            _forge_view = st.sidebar.selectbox("Forge view", ["All matches", "Core only", "Forward tests only"])
            try:
                from forge_rebuild import render as render_first_half_trials
                render_first_half_trials(st, _forge_frame, market=MARKETS.get(_forge_market),
                                         view=_forge_view, status=_card_return_status,
                                         fetch=_published_grade_bytes, changes=changed_starters)
            except Exception:
                st.warning("First-half trials are unavailable. Other Forge records are separate.")
            render_forge_moves(st, _forge_frame, market=MARKETS.get(_forge_market), standalone=True,
                               view=_forge_view, through=_card_return_status.get("through"))
    st.stop()

# Resolve stale mainline selections before attaching line-specific rules/tables.
# Saved ladder quotes can repair the display without another paid odds request.
from points15_moves_current import quote_rows as _resolve_primary_points
df = _resolve_primary_points(df)


# -------------------------
# Ensure injury columns exist (older CSV safe)
# -------------------------
if "Injury_Badge" not in df.columns:
    df["Injury_Badge"] = ""
if "Injury_Status" not in df.columns:
    df["Injury_Status"] = "Healthy"
if "Lineup_Status" not in df.columns:
    df["Lineup_Status"] = "Lineup pending"
# -------------------------
# Ensure drought columns exist (older CSV safe)
# -------------------------
for c in ["Best_Drought", "Drought_P", "Drought_A", "Drought_G", "Drought_SOG"]:
    if c not in df.columns:
        df[c] = ""
# -------------------------
# Ensure tier columns exist (older CSV safe)
# -------------------------
if "Talent_Tier" not in df.columns:
    df["Talent_Tier"] = "NONE"
if "Tier_Tag" not in df.columns:
    df["Tier_Tag"] = ""

# (Removed global Tier_Tag overwrite — keep tracker Tier_Tag as-is)

# -------------------------
# Ensure TEAM GF gate columns exist (older CSV safe)
# -------------------------
if "Team_GF_Gate" not in df.columns:
    df["Team_GF_Gate"] = True  # default "passes" if old CSV
if "Team_GF_Avg_L5" not in df.columns:
    df["Team_GF_Avg_L5"] = np.nan
if "Team_GF_L5" not in df.columns:
    df["Team_GF_L5"] = np.nan

# Create badge if missing (or overwrite if you want consistency)
if "GF_Gate_Badge" not in df.columns:
    # Normalize gate to bool (handles True/False, 1/0, "true"/"false")
    gate_bool = df["Team_GF_Gate"].astype(str).str.strip().str.lower().isin(["true","1","yes","y","t"])
    df["GF_Gate_Badge"] = np.where(
        gate_bool,
        "",  # passed gate = no badge
        "⛔ GF GATE"  # failed gate badge
    )




df = add_ui_columns(df)

# =========================
# ODDS / EV UI DERIVED COLS (readable)
# =========================
# Convert p_model / p_imp into human % columns and create a global 💰 marker.
for m in ["Points","GOALS (0.5)","Assists","ATG","SOG"]:
    pm = f"{m}_p_model_over"
    pi = f"{m}_p_imp_over"
    ev = f"{m}_EVpct_over"
    if pm in df.columns:
        df[f"{m}_Model%"] = (pd.to_numeric(df[pm], errors="coerce") * 100).round(1)
    if pi in df.columns:
        df[f"{m}_Imp%"] = (pd.to_numeric(df[pi], errors="coerce") * 100).round(1)
    if ev in df.columns:
        df[f"{m}_EV%"] = pd.to_numeric(df[ev], errors="coerce").round(1)

# --- Back-compat: some trackers provide EV% but not Plays_EV_* flags.
# If Plays_EV_* columns are missing, derive them from *_EVpct_over (>0) so 🔒 works.
if "Plays_EV_Points" not in df.columns and "Points_EVpct_over" in df.columns:
    df["Plays_EV_Points"] = pd.to_numeric(df["Points_EVpct_over"], errors="coerce").fillna(-999) > 0
if "Plays_EV_SOG" not in df.columns and "SOG_EVpct_over" in df.columns:
    df["Plays_EV_SOG"] = pd.to_numeric(df["SOG_EVpct_over"], errors="coerce").fillna(-999) > 0
if "Plays_EV_Assists" not in df.columns and "Assists_EVpct_over" in df.columns:
    df["Plays_EV_Assists"] = pd.to_numeric(df["Assists_EVpct_over"], errors="coerce").fillna(-999) > 0
if "Plays_EV_ATG" not in df.columns and "ATG_EVpct_over" in df.columns:
    df["Plays_EV_ATG"] = pd.to_numeric(df["ATG_EVpct_over"], errors="coerce").fillna(-999) > 0
if "Plays_EV_Goal" not in df.columns and "Goal_EVpct_over" in df.columns:
    df["Plays_EV_Goal"] = pd.to_numeric(df["Goal_EVpct_over"], errors="coerce").fillna(-999) > 0

# Replace Plays_EV_* booleans with a 💰 icon for readability (keep the original name)
for c in ["Plays_EV_Points","Plays_EV_Goal","Plays_EV_Assists","Plays_EV_ATG","Plays_EV_SOG"]:
    if c in df.columns:
        df[c] = df[c].apply(lambda x: "💰" if bool(x) else "")

# Global 💰 if any EV-play is active
_ev_play_cols = [c for c in ["Plays_EV_Points","Plays_EV_Goal","Plays_EV_Assists","Plays_EV_ATG","Plays_EV_SOG"] if c in df.columns]
if _ev_play_cols:
    df["💰"] = (df[_ev_play_cols].astype(str).apply(lambda r: any(v=="💰" for v in r), axis=1)).map(lambda x: "💰" if x else "")
else:
    # Keep existing 💰 if tracker provided it and no Plays_EV_* columns are present
    if "💰" not in df.columns:
        df["💰"] = ""


# =========================
# BETTING DISPLAY CLEANUP
# =========================
# Snap all *_Line columns to .0/.5 so you never see ugly 2.49999997 style floats.
for c in list(df.columns):
    if c.endswith("_Line") or c == "Line":
        df[c] = pd.to_numeric(df[c], errors="coerce").apply(snap_half)

# American odds should be whole numbers (no decimals)
for c in list(df.columns):
    if c.endswith("_Odds_Over") or c == "Odds":
        df[c] = pd.to_numeric(df[c], errors="coerce").apply(snap_int)


# --- slate size (safe)
try:
    slate_games = int(df["Game"].nunique())
except Exception:
    slate_games = 8
def _tier_color(conf):
    try:
        x = float(conf)
    except Exception:
        return "red"
    if x >= 76:
        return "green"
    if x >= 65:
        return "yellow"
    if x >= 55:
        return "blue"
    return "red"
def _green_conf_threshold(market: str, slate_games: int) -> int:
    # Normalize market aliases
    m = market.strip()

    if m.upper() in ("GOALS (0.5)", "GOAL 1+", "ATG", "ANYTIME GOAL"):
        m = "Goal"

    # Goal profile entry uses the current-season 93-point player screen.
    if m == "Goal":
        return 93
    if slate_games >= 8:
        return {"SOG": 75, "Points": 70, "Goal": 80, "Assists": 80}[m]
    elif slate_games >= 5:
        return {"SOG": 75, "Points": 70, "Goal": 80, "Assists": 80}[m]
    else:
        return {"SOG": 75, "Points": 70, "Goal": 80, "Assists": 80}[m]




# --- Earned greens (match YOUR columns)
thr_s = _green_conf_threshold("SOG", slate_games)
thr_p = _green_conf_threshold("Points", slate_games)
thr_s = _green_conf_threshold("SOG", slate_games)
# =========================
# GOAL — earned green (v2 proof-count + tier-aware drought)
# =========================

thr_g = _green_conf_threshold("GOALS (0.5)", slate_games)

# numeric safety
for c in ["Conf_Goal", "iXG%", "Med10_SOG", "Avg5_SOG", "Goalie_Weak", "Opp_DefWeak", "Reg_Gap_G10", "Drought_G"]:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

tier_g = safe_str(df, "Talent_Tier", "NONE").str.upper()
is_star_g = tier_g.isin(["ELITE", "STAR"])

# Tier-aware drought trigger:
# ELITE: >=2, STAR: >=3, NONE: >=4
goal_drought_ok = (
    ((tier_g == "ELITE") & (safe_num(df, "Drought_G", 0) >= 2)) |
    ((tier_g == "STAR")  & (safe_num(df, "Drought_G", 0) >= 3)) |
    (~tier_g.isin(["ELITE", "STAR"]) & (safe_num(df, "Drought_G", 0) >= 4))
)

# Proofs
proof_ixg = (safe_num(df, "iXG%", 0) >= 92)
proof_volume = (
    (safe_num(df, "Med10_SOG", 0) >= 3.0) |
    (safe_num(df, "Avg5_SOG", 0) >= 3.0)
)
proof_env = (
    (safe_num(df, "Goalie_Weak", 0) >= 70) |
    (safe_num(df, "Opp_DefWeak", 0) >= 70)
)
proof_due = (
    (safe_str(df, "Reg_Heat_G", "").str.strip().str.upper() == "HOT") |
    (safe_num(df, "Reg_Gap_G10", 0) >= 0.80) |
    goal_drought_ok
)

goal_proofs = pd.concat([proof_ixg, proof_volume, proof_env, proof_due], axis=1).fillna(False)
df["Goal_ProofCount"] = goal_proofs.sum(axis=1)

needed_g = np.where(is_star_g, 2, 3)

df["Green_Goal"] = (
    (safe_str(df, "Matrix_Goal", "").str.strip().str.lower() == "green")
    & ((safe_num(df, "Goal_Line", 0) == .5) | (safe_num(df, "ATG_Line", 0) == .5))
    & (safe_str(df, "Model_Stats_Season", "") == "2026-2027")
    & (safe_str(df, "Form_Season", "") == "2026-27")
)

# optional: debug why
def _goal_why(r):
    reasons = []
    if _get_num(r, "iXG%") >= 92:
        reasons.append("iXG")
    if (_get_num(r, "Med10_SOG") >= 3.0) or (_get_num(r, "Avg5_SOG") >= 3.0):
        reasons.append("VOL")
    if (_get_num(r, "Goalie_Weak") >= 70) or (_get_num(r, "Opp_DefWeak") >= 70):
        reasons.append("ENV")
    if str(_get(r, "Reg_Heat_G", "")).strip().upper() == "HOT" or _get_num(r, "Reg_Gap_G10") >= 0.80:
        reasons.append("DUE")
    if _get_num(r, "Drought_G") >= 2:
        reasons.append("DRT")
    return ",".join(reasons)

df["Goal_Why"] = ""
m = df["Green_Goal"].fillna(False)
df.loc[m, "Goal_Why"] = df.loc[m].apply(_goal_why, axis=1)


sog_volume_proof = (
    (safe_num(df, "Med10_SOG", 0) >= 3.0)
    | (safe_num(df, "Avg5_SOG", 0) >= 3.0)
)

# Regression/timing engine path:
# Your new finding: Drought_SOG == 1 is a meaningful "right now" timing state,
# and should allow SOG to be playable even when ShotIntent_Pct / volume proof aren't there yet.
sog_regression_proof = (
    (safe_num(df, "Drought_SOG", safe_num(df, "Drought_S", 0)) == 1)
)

df["Green_SOG"] = (
    (safe_num(df, "Conf_SOG_Move" if "Conf_SOG_Move" in df else "Conf_SOG", 0) >= thr_s)
    & (safe_str(df, "Matrix_SOG", "").str.strip().str.lower() == "green")
    & (
        (safe_num(df, "ShotIntent_Pct", 0) >= 90)
        | sog_volume_proof
        | sog_regression_proof
    )
)



# Current2.5 kit uses exactly the approved Green + confidence67 baseline.
_sog25_current = df.apply(is_current_sog25, axis=1)
_sog25_eligible = df.apply(sog_base_eligible, axis=1)
df.loc[_sog25_current, "Green_SOG"] = _sog25_eligible.loc[_sog25_current]

# Make SOG usable everywhere (market views + smash picks)
df["Plays_SOG"] = df["Green_SOG"].fillna(False)

# Optional: why string (helps debugging + "Why it fires" on SOG)
def _sog_why(r):
    reasons = []
    # Always call out when it is an earned/matrix green
    if str(_get(r, "Matrix_SOG", "")).strip().lower() == "green":
        reasons.append("MATRIX")
    if _get_num(r, "ShotIntent_Pct") >= 90:
        reasons.append("INT")
    if _get_num(r, "Med10_SOG") >= 3.0 or _get_num(r, "Avg5_SOG") >= 3.0:
        reasons.append("VOL")
    if _get_num(r, "iXG%") >= 90:
        reasons.append("iXG")
    if _get_num(r, "Goalie_Weak") >= 70 or _get_num(r, "Opp_DefWeak") >= 70:
        reasons.append("ENV")
    if _get_num(r, "Reg_Gap_S10") >= 1.0 or str(_get(r, "Reg_Heat_S", "")).upper() in ["HOT", "DUE"]:
        reasons.append("REG")
    d_sog = _get(r, "Drought_SOG", None)
    if d_sog is None or d_sog == "":
        d_sog = _get_num(r, "Drought_S")

    try:
        d_sog = float(d_sog)
    except Exception:
        d_sog = 0.0

    if d_sog == 1:
        reasons.append("DRT1")
    elif d_sog >= 3:
        reasons.append("DRT")

    return ",".join(reasons)


# Preserve any existing SOG_Why from tracker, but backfill when blank (common for earned greens)
if "SOG_Why" not in df.columns:
    df["SOG_Why"] = ""
df["SOG_Why"] = df["SOG_Why"].fillna("").astype(str)
m = df["Green_SOG"].fillna(False) & (df["SOG_Why"].isna() | (df["SOG_Why"].astype(str).str.strip() == ""))
df.loc[m, "SOG_Why"] = df.loc[m].apply(_sog_why, axis=1)


# =========================
# POINTS — earned green (v3 proof-count, more accurate)
# =========================

thr_p = _green_conf_threshold("Points", slate_games)

# numeric safety
for c in [
    "Conf_Points",
    "iXG%", "iXA%",
    "Med10_SOG", "Avg5_SOG",
    "Goalie_Weak", "Opp_DefWeak",
        "Opp_SA_Avg_L10", "Opp_GA_Avg_L10",
    "team_5v5_xGF60_pct",
    "Reg_Gap_P10", "Drought_P",
    "TOI_Pct",
    "Assist_Volume", "i5v5_primaryAssists60",
]:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

# ---- Proofs (4 lanes) ----
# 1) Finisher involvement
proof_finisher = (
    (safe_num(df, "iXG%", 0) >= 90)
    | (safe_num(df, "Med10_SOG", 0) >= 3.0)
    | (safe_num(df, "Avg5_SOG", 0) >= 3.0)
)

# 2) Playmaking involvement
proof_playmaker = (
    (safe_num(df, "iXA%", 0) >= 90)
    | (safe_num(df, "Assist_Volume", 0) >= 6)
    | (safe_num(df, "i5v5_primaryAssists60", 0) >= 0.50)
)

# 3) Environment (you need events to get points)
proof_env = (
    (safe_num(df, "team_5v5_xGF60_pct", 0) >= 65)
    | (safe_num(df, "Goalie_Weak", 0) >= 70)
    | (safe_num(df, "Opp_DefWeak", 0) >= 70)
)

# 4) Due lane (regression/drought)
proof_due = (
    (safe_str(df, "Reg_Heat_P", "").str.strip().str.upper() == "HOT")
    | (safe_num(df, "Reg_Gap_P10", 0) >= 1.25)
    | (safe_num(df, "Drought_P", 0) >= 3)
)

points_proofs = pd.concat(
    [proof_finisher, proof_playmaker, proof_env, proof_due],
    axis=1
).fillna(False)

df["Points_ProofCount"] = points_proofs.sum(axis=1)

# Tier-aware gate (ELITE/STAR can pass with 2 proofs; others need 3)
tier = safe_str(df, "Talent_Tier", "NONE").str.upper()
is_star = tier.isin(["ELITE", "STAR"])

needed = np.where(is_star, 2, 3)

df["Green_Points"] = (
    (safe_num(df, "Conf_Points", 0) >= thr_p)
    & (safe_str(df, "Matrix_Points", "").str.strip().str.lower() == "green")
    & (df["Points_ProofCount"] >= needed)
)

# Make Points usable everywhere + revive 🔥
df["Plays_Points"] = df["Green_Points"].fillna(False)
# refresh 🔥 now that Plays_Points is defined in-streamlit
df["🔥"] = df["Plays_Points"].map(lambda x: "🔥" if bool(x) else "")


# Optional: why string (helps debugging)
def _points_why(r):
    reasons = []
    if _get_num(r, "iXG%") >= 90 or _get_num(r, "Med10_SOG") >= 3.0 or _get_num(r, "Avg5_SOG") >= 3.0:
        reasons.append("FIN")
    if _get_num(r, "iXA%") >= 90 or _get_num(r, "Assist_Volume") >= 6 or _get_num(r, "i5v5_primaryAssists60") >= 0.50:
        reasons.append("PLY")
    if _get_num(r, "team_5v5_xGF60_pct") >= 65 or _get_num(r, "Goalie_Weak") >= 70 or _get_num(r, "Opp_DefWeak") >= 70:
        reasons.append("ENV")
    if str(_get(r, "Reg_Heat_P", "")).strip().upper() == "HOT" or _get_num(r, "Reg_Gap_P10") >= 1.25 or _get_num(r, "Drought_P") >= 3:
        reasons.append("DUE")
    return ",".join(reasons)

df["Points_Why"] = ""
mask = df["Green_Points"].fillna(False)
df.loc[mask, "Points_Why"] = df.loc[mask].apply(_points_why, axis=1)

# Confidence colors reflect the displayed score only, never Matrix_SOG or move eligibility.
df["Color_SOG"] = column_or(df, "Conf_SOG", np.nan).apply(sog_confidence_color)
df["Color_Points"] = safe_num(df, "Conf_Points", 0).apply(_tier_color) if "Conf_Points" in df.columns else "red"
# Current0.5 kit uses confidence77; leave1.5 presentation unchanged.
df = attach_points_moves(df)
_points_current05 = safe_num(df, "Points_Line", 0).eq(0.5) & safe_num(df, "Conf_Points", 0).ge(77)
df.loc[_points_current05, "Color_Points"] = "green"
df.loc[safe_num(df, "Points_Line", 0).eq(0.5), "Plays_Points"] = df.loc[safe_num(df, "Points_Line", 0).eq(0.5), "Points_Attack"].ne("")
df["Color_Goal"] = safe_num(df, "Conf_Goal", 0).apply(_tier_color) if "Conf_Goal" in df.columns else "red"


# =========================
# ASSISTS — earned green rule (v1 FINAL)  ✅ ADDED HERE
# =========================
# Ensure required columns exist (older CSV safe)
if "Conf_Assists" not in df.columns:
    df["Conf_Assists"] = 0
if "Matrix_Assists" not in df.columns:
    df["Matrix_Assists"] = ""
if "iXA%" not in df.columns:
    df["iXA%"] = np.nan
if "v2_player_stability" not in df.columns:
    df["v2_player_stability"] = np.nan
if "team_5v5_xGF60_pct" not in df.columns:
    df["team_5v5_xGF60_pct"] = np.nan
if "Assist_Volume" not in df.columns:
    df["Assist_Volume"] = np.nan
if "i5v5_primaryAssists60" not in df.columns:
    df["i5v5_primaryAssists60"] = np.nan

# Newer trackers
if "Assists_Line" not in df.columns:
    df["Assists_Line"] = np.nan
if "PP_iXA60" not in df.columns:
    df["PP_iXA60"] = np.nan
if "Team_GF_L5" not in df.columns:
    df["Team_GF_L5"] = np.nan

# Optional columns
if "Talent_Tier" not in df.columns:
    df["Talent_Tier"] = ""
if "Plays_Assists" not in df.columns:
    df["Plays_Assists"] = False

# numeric safety
for c in ["iXA%", "Conf_Assists", "v2_player_stability", "team_5v5_xGF60_pct", "Assist_Volume", "i5v5_primaryAssists60"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df["Assist_ProofCount"] = 0
df["Assist_Why"] = ""

proof_ixA = (df["iXA%"] >= 92)
proof_v2 = (df["v2_player_stability"] >= 65)
proof_team = (df["team_5v5_xGF60_pct"] >= 65)
proof_vol = (
    (df["Assist_Volume"] >= 6)
    | (df["i5v5_primaryAssists60"] >= 0.50)
)

proofs = pd.concat([proof_ixA, proof_v2, proof_team, proof_vol], axis=1).fillna(False)
df["Assist_ProofCount"] = proofs.sum(axis=1)

tier = df["Talent_Tier"].astype(str).str.upper()
is_star = tier.isin(["ELITE", "STAR"])

# Base shell: Assists_Line=0.5 | Matrix Green | Conf ≥ 80 (EV ignored)
assists_green_earned = (
    (safe_str(df, "Matrix_Assists", "").str.strip().str.lower() == "green")
    & (safe_num(df, "Conf_Assists", 0) >= 80)
    & (np.isclose(safe_num(df, "Assists_Line", 0).astype(float), 0.5))
)

df["Plays_Assists"] = assists_green_earned.fillna(False)
def _assist_why(r):
    reasons = []
    if _get_num(r, "iXA%") >= 92:
        reasons.append("iXA")
    if _get_num(r, "v2_player_stability") >= 65:
        reasons.append("v2")
    if _get_num(r, "team_5v5_xGF60_pct") >= 65:
        reasons.append("xGF")
    if (_get_num(r, "Assist_Volume") >= 6) or (_get_num(r, "i5v5_primaryAssists60") >= 0.50):
        reasons.append("VOL")
    return ",".join(reasons)

df.loc[assists_green_earned, "Assist_Why"] = df.loc[assists_green_earned].apply(_assist_why, axis=1)

# append Play_Tag
df.loc[assists_green_earned, "Play_Tag"] = np.where(
    df.loc[assists_green_earned, "Play_Tag"].astype(str).str.len() > 0,
    df.loc[assists_green_earned, "Play_Tag"].astype(str) + " | 🅰️ ASSISTS EARNED",
    "🅰️ ASSISTS EARNED"
)

df["Color_Assists"] = safe_num(df, "Conf_Assists", 0).apply(_tier_color)
df["Green_Assists"] = df["Plays_Assists"].fillna(False)
# =========================
# 🔥 GLOBAL PLAY FLAG (any market)
# =========================
df["🔥"] = (
    to_bool_series(column_or(df, "Plays_Points", False))
    | to_bool_series(column_or(df, "Plays_Assists", False))
    | to_bool_series(column_or(df, "Green_SOG", False))
    | to_bool_series(column_or(df, "Green_Goal", False))
).map(lambda x: "🔥" if bool(x) else "")



# Header info
left, right = st.columns([3, 2])
with left:
    st.caption(f"Source: **{source}**")
    if source == "latest":
        st.caption(f"Loaded: **{os.path.basename(latest_path)}**")
with right:
    if "Date" in df.columns:
        st.caption(f"Date: **{df['Date'].iloc[0]}**")
    st.caption(f"Rows: **{len(df)}**")

goal_conf_version = str(df["Goal_Conf_Version"].iloc[0]).strip() if not df.empty and "Goal_Conf_Version" in df.columns else ""
if goal_conf_version == "profile-2026-27-v1":
    st.caption("Goal confidence: **NEW 2026–27 profile · 82% individual xG + 18% ice time**")
else:
    st.caption("Goal confidence: **prior score in this saved tracker** · Run / Refresh after the update loads for the new profile.")

if source == "latest":
    checked_raw = df.iloc[0].get("Odds_Checked_UTC") if not df.empty else None
    checked = pd.to_datetime(checked_raw, utc=True, errors="coerce")
    if pd.notna(checked):
        checked_ct = checked.tz_convert("America/Chicago")
        age_minutes = (datetime.now(timezone.utc) - checked.to_pydatetime()).total_seconds() / 60
        st.caption(f"Odds checked: **{checked_ct:%b %d, %I:%M %p} CT** · saved snapshot")
        if age_minutes >= 30:
            st.warning("These odds were checked over 30 minutes ago. Run / Refresh slate for a new feed check, then confirm the price at the book.")
    else:
        st.caption("Odds check time was not recorded in this tracker. Refresh the slate for a timestamped quote snapshot.")

if _card_return_status.get("through"):
    st.caption("Move returns graded through **" + _card_return_status["through"] + "** · saved pregame records only · version baselines fixed")
    st.warning("Known pregame capture gaps, verified Dec 1: Nov 27 (8 games), Nov 29 (MIN@CHI), Nov 30 (OTT@NSH). These missing games are excluded from move returns, not counted as losses. A grading date does not mean complete slate coverage.")

if source == "latest" and "Injury_Reports_Count" in df.columns and not df.empty:
    reported = pd.to_numeric(df["Injury_Reports_Count"], errors="coerce").iloc[0]
    excluded_count = pd.to_numeric(df.get("Injury_Excluded_Count", pd.Series(0, index=df.index)), errors="coerce").iloc[0]
    if pd.notna(reported) and reported > 0:
        st.caption(f"Injury check: {int(reported)} status reports · {int(excluded_count) if pd.notna(excluded_count) else 0} unavailable skaters removed before this tracker was saved.")
    else:
        st.warning("Injury feed returned no status reports on this run. Verify lineups before using the board.")

if source == "latest" and "Roster_Status" in df.columns and not df.empty:
    statuses = df["Roster_Status"].fillna("Unverified").astype(str)
    verified = int(statuses.eq("Active roster").sum())
    unverified = int((~statuses.eq("Active roster")).sum())
    watch = int(df.get("Roster_Watch", pd.Series(False, index=df.index)).fillna(False).astype(str).str.casefold().isin({"true", "1"}).sum())
    st.caption(f"Official NHL roster check: {verified} active skaters verified · {watch} odds-only returners/newcomers.")
    if unverified:
        st.warning(f"{unverified} skaters could not be roster verified. Check tonight's lineup before using their cards.")
    dressed = int(df["Lineup_Status"].eq("Dressed").sum())
    pending = int(df["Lineup_Status"].eq("Lineup pending").sum())
    st.caption(f"Tonight's lineup: {dressed} skaters verified in an official NHL game roster · {pending} pending. Active roster and no injury report do not confirm a player will dress.")
    if "Lineup_Excluded_Count" in df.columns:
        removed = pd.to_numeric(df["Lineup_Excluded_Count"], errors="coerce").fillna(0).max()
        if removed:
            st.caption(f"{int(removed)} player(s) absent from a complete official game roster were removed during the saved run.")

if source == "latest" and not df.empty and "StartTimeUTC" in df.columns:
    now_utc = pd.Timestamp.now(tz="UTC")
    starts = pd.to_datetime(df["StartTimeUTC"], utc=True, errors="coerce")
    close_games = starts.between(now_utc - pd.Timedelta(minutes=10),
                                 now_utc + pd.Timedelta(minutes=90)).any()
    if close_games:
        stale_checks = []
        for field, label in (("Injury_Check_UTC", "injury"), ("Goalie_Check_UTC", "goalie matchup")):
            checked = pd.to_datetime(df.iloc[0].get(field), utc=True, errors="coerce")
            if pd.isna(checked) or now_utc - checked > pd.Timedelta(minutes=30):
                stale_checks.append(label)
        if stale_checks:
            st.warning("Game time is close and the saved " + " and ".join(stale_checks)
                       + " check is over 30 minutes old or missing. Run / Refresh slate before using these cards.")

ambiguous_names = int(df.get("Odds_Name_Ambiguous", pd.Series(False, index=df.index)).fillna(False).sum())
if ambiguous_names:
    st.warning(f"{ambiguous_names} skaters share a name with a teammate. Their name-only book quotes are withheld until the feed identifies the correct player.")

if source == "demo":
    st.warning(
        "**Synthetic preview · fictional players and odds.** These sample cards demonstrate the app's design; "
        "they are not real slate picks. Upload a current tracker or use owner controls to refresh before using any picks."
    )

if "Model_Stats_Season" in df.columns and "Date" in df.columns and not df.empty:
    stats_season = str(df["Model_Stats_Season"].iloc[0]).strip()
    tracker_day = pd.to_datetime(df["Date"].iloc[0], errors="coerce")
    if stats_season[:4].isdigit() and pd.notna(tracker_day):
        current_start = tracker_day.year if tracker_day.month >= 7 else tracker_day.year - 1
        if int(stats_season[:4]) < current_start:
            st.warning(
                f"**Early-season model inputs:** skater stats are from {stats_season}. "
                "Current rosters and roles may differ; review the tracker before using its move cards."
            )

if source == "latest" and "Date" in df.columns:
    loaded_dates = pd.to_datetime(df["Date"], errors="coerce").dropna()
    if not loaded_dates.empty:
        loaded_day = loaded_dates.max().date()
        if loaded_day < datetime.now(ZoneInfo("America/Chicago")).date():
            st.warning(
                f"Saved tracker is for {loaded_day.isoformat()}. "
                "Choose today's slate date and click Run / Refresh slate before using the board."
            )

odds_columns = [col for col in ("Points_Odds_Over", "Assists_Odds_Over", "SOG_Odds_Over", "Goal_Odds_Over", "ATG_Odds_Over", "BDL_PPP_Odds") if col in df.columns]
if source == "latest":
    priced_counts = rank_priced_slate(df)
    market_counts = {
        "Goals": len(priced_counts["Carry"]),
        "Assists": len(priced_counts["Support"]),
        "Points": len(priced_counts["Tank"]),
        "Shots": len(priced_counts["Jungle"]),
        "Power play": len(priced_ppp_quotes(df, line_filter=0.5)),
    }
    st.caption("Priced player props · " + " · ".join(f"{name}: {count}" for name, count in market_counts.items()))
    if any(count == 0 for count in market_counts.values()) and any(market_counts.values()):
        st.info("This is a partial odds slate. Check back as sportsbooks post the remaining player markets.")
if not odds_columns or not any(pd.to_numeric(df[col], errors="coerce").notna().any() for col in odds_columns):
    st.warning("No sportsbook odds are available in this tracker. Model moves can still be reviewed, but check the line and price before placing a bet.")

if owner_access:
    with st.expander("Check the blade · slate review (owner)"):
        previous_slate = st.session_state.get("blade_previous_slate") if source == "latest" else None
        audit = _check_blade(df, previous=previous_slate,
                             selected_day=slate_date if source == "latest" else None)
        st.caption(
            f"Saved slate: {audit['teams']} teams · {audit['players']} skaters · "
            + " · ".join(f"{market} {count}" for market, count in audit["counts"].items())
        )
        st.caption(
            "Read-only checks of the saved tracker and, when available, the previous same-day run. "
            "Flags ask for a closer look; they are not predicted hit rates or automatic changes to cards."
        )
        findings = [
            {"Level": "Action", "Scope": "Slate", "Market": "", "Player": "", "Team": "",
             "Check": "Saved tracker coverage", "Evidence": message}
            for message in (_saved_integrity or {}).get("warnings", [])
        ] + audit["findings"]
        if findings:
            action_count = sum(item["Level"] == "Action" for item in findings)
            st.write(f"**{action_count} action flags · {len(findings) - action_count} watch flags**")
            st.dataframe(pd.DataFrame(findings), width="stretch", hide_index=True)
        else:
            st.success("No exceptions found in the saved tracker checks.")
        if previous_slate is None:
            st.caption("Same-day change checks begin after the next Run / Refresh on this app session.")
        today_ct = datetime.now(ZoneInfo("America/Chicago")).date()
        if audit.get("slate_day") == today_ct:
            source_stamp = (str(audit["slate_day"]), str(df.iloc[0].get("Odds_Checked_UTC", "")))
            st.caption("Compare the saved tracker with fresh NHL and MoneyPuck season records. This checks source coverage and PP minutes; it does not confirm tonight's PP unit. Live sources are cached for 30 minutes.")
            if st.button("Check fresh season sources", key="blade_source_check"):
                season_start = today_ct.year if today_ct.month >= 7 else today_ct.year - 1
                season_id = season_start * 10000 + season_start + 1
                with st.spinner("Comparing current season sources…"):
                    try:
                        nhl_rows, nhl_checked = _cached_league_skaters(season_id)
                        mp_rows, mp_updated = _cached_moneypuck_skaters(season_start)
                        live_rows = league_season_rows(nhl_rows, mp_rows)
                        starts = pd.to_datetime(df.get("StartTimeUTC", pd.Series(pd.NaT, index=df.index)), utc=True, errors="coerce")
                        future = df.loc[starts.notna() & (starts > pd.Timestamp.now(tz="UTC"))]
                        checks = _compare_slate_sources(future, live_rows)
                        st.session_state["blade_source_result"] = (
                            source_stamp, checks, nhl_checked, mp_updated, len(future)
                        )
                    except Exception as exc:
                        st.error(f"Fresh source comparison unavailable ({type(exc).__name__}).")
            source_result = st.session_state.get("blade_source_result")
            if source_result and source_result[0] == source_stamp:
                _, checks, nhl_checked, mp_updated, compared = source_result
                st.caption(f"Compared {compared} skaters in games not yet started · NHL checked {nhl_checked} UTC · MoneyPuck updated {mp_updated}.")
                if checks:
                    st.warning(f"{len(checks)} source differences to review. These can reflect update timing.")
                    st.dataframe(pd.DataFrame(checks), width="stretch", hide_index=True)
                    if _owner_setting("TYPESAFE_API_KEY"):
                        chosen_source = st.selectbox(
                            "Source difference for Jev", range(len(checks)), key="blade_source_candidate",
                            format_func=lambda index: f"{checks[index]['Player']} · {checks[index]['Source check']}",
                        )
                        if st.button("Review source difference with Jev", key="blade_source_jev"):
                            with st.spinner("Reviewing supplied source evidence…"):
                                try:
                                    result = _jev_source_review(checks[chosen_source], nhl_checked, mp_updated,
                                                                _owner_setting("TYPESAFE_API_KEY"))
                                    st.session_state["blade_source_jev_result"] = (source_stamp, chosen_source, result)
                                except (RuntimeError, ValueError) as exc:
                                    st.error(str(exc))
                        jev_result = st.session_state.get("blade_source_jev_result")
                        if jev_result and jev_result[:2] == (source_stamp, chosen_source):
                            answer = jev_result[2]["answer"]
                            st.write(f"Jev interpretation: **{answer['choice'].replace('_', ' ').title()}** · label confidence {answer.get('confidence', 0):.0%}")
                            st.caption("This label describes the supplied evidence. It does not verify either feed or predict the prop.")
                            with st.expander("Source fields sent to Jev"):
                                st.json(jev_result[2]["state"])
                else:
                    st.success("No large game-count or PP ice-time differences in the compared skaters.")
        candidates = audit["review_candidates"]
        if candidates and _owner_setting("TYPESAFE_API_KEY"):
            blade_stamp = (
                str(df["Date"].iloc[0]),
                str(df["Odds_Checked_UTC"].iloc[0]) if "Odds_Checked_UTC" in df.columns else "",
            )
            st.caption("Optional Jev review: choose a flagged card. This makes one paid API request and does not change the board.")
            selected = st.selectbox(
                "Flagged card", range(len(candidates)), key="blade_jev_candidate",
                format_func=lambda index: (
                    f"{candidates[index]['player']} · {candidates[index]['market']} · "
                    f"{candidates[index]['issues'][0]}"
                ),
            )
            if st.button("Review flagged card with Jev", key="blade_jev_review"):
                candidate = candidates[selected]
                with st.spinner("Checking the flagged card…"):
                    try:
                        result = _jev_review(candidate["row"], candidate["market"],
                                             _owner_setting("TYPESAFE_API_KEY"))
                        st.session_state["blade_jev_result"] = (blade_stamp, candidate["player"], result)
                    except (RuntimeError, ValueError) as exc:
                        st.error(str(exc))
            flagged_result = st.session_state.get("blade_jev_result")
            if flagged_result and flagged_result[0] == blade_stamp:
                _, player, result = flagged_result
                st.write(f"**Jev review · {player} · {result['market']}**")
                for name, label in (("opportunity", "Opportunity"), ("matchup", "Matchup"),
                                    ("evidence", "Evidence")):
                    answer = result["answers"][name]
                    st.write(f"{label}: **{answer.get('choice', 'unknown').title()}** · label confidence {answer.get('confidence', 0):.0%}")
                st.caption("Jev's label confidence is not a betting probability. Review the flagged source fields before acting.")
            st.caption("Slate review: one request per unique flagged player and prop, capped at eight paid requests. Results are saved in this browser session until the slate changes.")
            batch_result = st.session_state.get("blade_jev_batch")
            if st.button("Review up to 8 flagged cards with Jev", key="blade_jev_batch_button",
                         disabled=bool(batch_result and batch_result[0] == blade_stamp)):
                with st.spinner("Reviewing flagged cards…"):
                    st.session_state["blade_jev_batch"] = (
                        blade_stamp, _jev_batch_review(candidates, _owner_setting("TYPESAFE_API_KEY"))
                    )
            batch_result = st.session_state.get("blade_jev_batch")
            if batch_result and batch_result[0] == blade_stamp:
                batch_frame = pd.DataFrame(batch_result[1])
                st.dataframe(batch_frame, width="stretch", hide_index=True)
                st.download_button("Download Jev shadow results for grading",
                                   batch_frame.to_csv(index=False).encode("utf-8"),
                                   file_name=f"jev_shadow_{blade_stamp[0]}.csv", mime="text/csv")
                st.caption("These labels are research observations, not tested hit probabilities or automatic card changes.")
    with st.expander("Tracker columns (owner)"):
        st.write(list(df.columns))
    with st.expander("TypeSafe Jev · shadow review (owner)"):
        st.caption(
            "Review one player and prop at a time. Jev labels opportunity, matchup, and data coverage "
            "from saved pregame fields. Its confidence describes the label, not the chance a bet wins. "
            "This review never changes the cards, moves, prices, or tracker."
        )
        if not _owner_setting("TYPESAFE_API_KEY"):
            st.info("Add TYPESAFE_API_KEY to this app's Secrets to enable the trial.")
        elif "Player" not in df.columns or df.empty:
            st.info("Load a tracker to review a player.")
        else:
            tracker_stamp = (
                str(df["Date"].iloc[0]) if "Date" in df.columns else "",
                str(df["Odds_Checked_UTC"].iloc[0]) if "Odds_Checked_UTC" in df.columns else "",
            )
            labels = [
                f"{row.get('Player', 'Unknown')} · {row.get('Team', '')} · {row.get('Game', '')}"
                for _, row in df.iterrows()
            ]
            with st.form("jev_shadow_form"):
                market = st.selectbox("Prop", ("Goals", "Assists", "Points", "Shots", "Power play"))
                player_index = st.selectbox(
                    "Player", range(len(labels)), format_func=lambda index: labels[index]
                )
                submitted = st.form_submit_button("Review with Jev")
            if submitted:
                row = df.iloc[player_index]
                with st.spinner("Checking pregame context with Jev…"):
                    try:
                        st.session_state["jev_shadow_result"] = _jev_review(
                            row, market, _owner_setting("TYPESAFE_API_KEY")
                        )
                        st.session_state["jev_shadow_player"] = labels[player_index]
                        st.session_state["jev_shadow_tracker_stamp"] = tracker_stamp
                    except (RuntimeError, ValueError) as exc:
                        st.error(str(exc))
            result = st.session_state.get("jev_shadow_result")
            if result and st.session_state.get("jev_shadow_tracker_stamp") == tracker_stamp:
                st.markdown(f"**{st.session_state.get('jev_shadow_player', '')} · {result['market']}**")
                answer_labels = {"opportunity": "Player opportunity", "matchup": "Matchup", "evidence": "Data coverage"}
                for name, label in answer_labels.items():
                    answer = result["answers"][name]
                    st.write(f"{label}: **{answer.get('choice', 'unknown').title()}** · label confidence {answer.get('confidence', 0):.0%}")
                st.caption(f"TypeSafe model: {result['model']}. For research only; labels have not been graded against outcomes.")
                usage = result.get("usage", {})
                if usage:
                    st.caption(f"API usage: {usage.get('input_tokens', 0)} input tokens, {usage.get('output_tokens', 0)} output tokens.")
                with st.expander("Fields sent for this review"):
                    st.json(result["state"])

def _render_season_skater_form(df_f: pd.DataFrame, slate_day: str) -> None:
    season = season_for_day(slate_day)
    today_ct = datetime.now(ZoneInfo("America/Chicago")).date().isoformat()
    season_start = int(season[:4])
    season_id = season_start * 10000 + season_start + 1
    st.markdown("### Skater form")
    live_rows = []
    try:
        nhl_rows, nhl_checked = _cached_league_skaters(season_id)
        try:
            mp_rows, mp_updated = _cached_moneypuck_skaters(season_start)
        except Exception as exc:
            mp_rows, mp_updated = None, "Unavailable"
            st.warning(f"Current MoneyPuck feed unavailable ({type(exc).__name__}); NHL box-score totals are still shown.")
        live_rows = league_season_rows(nhl_rows, mp_rows)
    except Exception as exc:
        st.warning(f"Live NHL season totals unavailable ({type(exc).__name__}); showing the saved tracker sample.")
    if live_rows:
        st.caption(f"{season} regular season · {len(live_rows)} league skaters · NHL totals checked {nhl_checked} UTC · [MoneyPuck.com](https://moneypuck.com/data.htm) file updated {mp_updated}. Live sources are cached for 30 minutes.")
        min_gp = st.selectbox("Minimum games played", (1, 2, 3, 5), index=0)
        team_options = sorted({row["Team"] for row in live_rows if row["Team"]})
        team_filter = st.selectbox("Team", ["All teams"] + team_options, key="season_team")
        name_filter = st.text_input("Find player", key="season_player").strip().lower()
        sort_choices = {
            "Games played": "GP", "Points/game": "P/GP", "Total points": "P",
            "Goals": "G", "Assists": "A", "Shots/game": "SOG/GP",
            "Power-play points": "PPP", "MoneyPuck xG/game": "xG/GP",
            "MoneyPuck attempts/game": "Attempts/GP",
            "MoneyPuck xG/60": "xG/60", "5v5 on-ice xG%": "5v5 xG%",
            "PP ice time/game": "PP TOI/GP",
        }
        sort_label = st.selectbox("Sort season stats", tuple(sort_choices), index=0)
        visible = [row for row in live_rows if row["GP"] >= min_gp
                   and (team_filter == "All teams" or row["Team"] == team_filter)
                   and (not name_filter or name_filter in row["Player"].lower())]
        sort_field = sort_choices[sort_label]
        visible.sort(key=lambda row: (row[sort_field] if row[sort_field] is not None else -1, row["GP"]), reverse=True)
        st.caption(f"{len(visible)} skaters shown. MoneyPuck GP may lag NHL GP while its nightly file updates. Goals − xG uses MoneyPuck's own goals and xG; it is descriptive, not a bounce-back forecast.")
        if visible:
            st.dataframe(pd.DataFrame(visible).drop(columns="_id"), width="stretch", hide_index=True)
            by_id = {row["_id"]: row for row in visible}
            selected_id = st.selectbox("Player form", list(by_id),
                                       format_func=lambda pid: f'{by_id[pid]["Player"]} · {by_id[pid]["Team"]}')
            selected = by_id[selected_id]
            st.markdown(f'**{selected["Player"]} · MoneyPuck current-season form**')
            if selected["MP GP"] is None:
                st.info("No current-season MoneyPuck summary for this player yet.")
            else:
                st.caption(f'MoneyPuck has {selected["MP GP"]} games for this player; NHL has {selected["GP"]}. MoneyPuck updates nightly and can trail the official log.')
                st.dataframe(pd.DataFrame([{
                    "MP games": selected["MP GP"], "xG": selected["xG"],
                    "xG/game": selected["xG/GP"], "Goals − xG": selected["Goals − xG"],
                    "Shot attempts": selected["Attempts"], "Attempts/game": selected["Attempts/GP"],
                    "5v5 on-ice xG%": selected["5v5 xG%"], "PP TOI/game": selected["PP TOI/GP"],
                }]), width="stretch", hide_index=True)
            try:
                form = compact_regular_log(_cached_player_log(selected_id, season_id), today_ct)
                games = (form or {}).get("games") or []
                if games:
                    dated = [{"Date": game["d"], "G": game["g"], "A": game["a"],
                              "P": game["g"] + game["a"], "SOG": game["s"],
                              "PPP": game["pp"], "TOI": game["toi"], "Home/Away": game["h"]}
                             for game in games]
                    last_five = games[:5]
                    st.caption(f'Official NHL recent form · last {len(last_five)}: '
                               f'{sum(game["g"] + game["a"] for game in last_five)} points, '
                               f'{sum(game["s"] for game in last_five)} shots · dated games newest first. '
                               'Game-by-game xG is not supplied by this MoneyPuck season file.')
                    st.dataframe(pd.DataFrame(dated), width="stretch", hide_index=True)
            except Exception:
                st.info("This player's game log is temporarily unavailable.")
        else:
            st.info("No skaters match these filters.")
    else:
        season_stats, _season_logs = current_season_rows(df_f.to_dict("records"), season, slate_day)
        st.caption(f"Live sources are unavailable; showing the saved tracker sample for {slate_day}.")
        if not season_stats:
            st.info("No completed current-season games are in this tracker yet.")
        else:
            st.dataframe(pd.DataFrame(season_stats).drop(columns="_key"), width="stretch", hide_index=True)

slate_sort = "Top ranked"
if page in {"⚔️ Warlords of the Night", "Scout Board", "Points", "Assists", "SOG",
            "GOALS (0.5)", "Power Play"}:
    slate_sort = st.sidebar.selectbox(
        "Slate order", BOARD_ORDERS,
        help="Reorders cards and tables without changing any moves. You can also click table headings to sort a column.",
        key="slate_order",
    )

df_f = filter_common(df)

if page in {"✓ My Played picks", "📣 Tail list"}:
    render_pick_list(public=page == "📣 Tail list", owner_access=owner_access,
                     setting=_owner_setting, output_dir=OUTPUT_DIR)
    st.stop()

# Saved odds are a pregame snapshot. Keep historical pages intact, but remove
# games more than 10 minutes past their listed start from today's betting boards.
pregame_pages = {
    "⚔️ Warlords of the Night", "Scout Board", "🔥 Hot Players", "Points", "Assists", "SOG",
    "GOALS (0.5)", "Power Play", "🧪 Dagger Lab", "🪜 Ladder Alerts",
}
if source == "latest" and page in pregame_pages and "StartTimeUTC" in df_f.columns:
    starts = pd.to_datetime(df_f["StartTimeUTC"], utc=True, errors="coerce")
    started = starts.notna() & starts.add(pd.Timedelta(minutes=10)).le(pd.Timestamp.now(tz="UTC"))
    if started.any():
        hidden_games = df_f.loc[started, "Game"].dropna().nunique() if "Game" in df_f.columns else 0
        df_f = df_f.loc[~started].copy()
        st.caption(f"{hidden_games} game(s) more than 10 minutes past their listed start and hidden from current betting boards. Saved results remain available in Results, Ledger, and Raw CSV.")
slate_start_by_game = _slate_start_times(df_f)

# Common search, team, and matchup controls apply to every page. Class move
# thresholds never remove a player from the priced slate tables.
if page != "⚔️ Warlords of the Night":
    show_games_times(df_f)

_forge_props = {"Points": "Points", "Assists": "Assists", "GOALS (0.5)": "Goal",
                "SOG": "SOG", "Power Play": "PPP"}
if source == "latest" and ("Forge_Version" in df_f or "Forge_Trial_Version" in df_f):
    if page in _forge_props or page in {"Scout Board", "🔥 Hot Players"}:
        from forge_live import render as render_forge_moves
        render_forge_moves(st, df_f, market=_forge_props.get(page), compact=True,
                           folded=page in {"Scout Board", "🔥 Hot Players"},
                           through=_card_return_status.get("through"))


# =========================
# BOARD
# =========================
if page == "⚔️ Warlords of the Night":
    if source == "upload":
        st.caption("Uploaded tracker · historical move records · pregame slate tags must be frozen for forward grading")
    dates = pd.to_datetime(df.get("Date", pd.Series(dtype=str)), errors="coerce").dropna().dt.date
    night = None
    if not dates.empty:
        nights = sorted(dates.unique(), reverse=True)
        night = st.selectbox("Slate night", nights, index=0, key="warlords_night_date")
    filtered_dates = pd.to_datetime(df_f.get("Date", pd.Series(index=df_f.index, dtype=str)), errors="coerce").dt.date
    night_df = df_f.loc[filtered_dates.eq(night)] if night is not None else df_f
    slate_day = night.isoformat() if night is not None else datetime.now(ZoneInfo("America/Chicago")).date().isoformat()
    from hot_players_ui import render_banner as hot_players_banner
    _hot_dates = pd.to_datetime(df.get("Date", pd.Series(index=df.index, dtype=str)), errors="coerce").dt.date
    _hot_frame = df.loc[_hot_dates.eq(night)].copy() if night is not None else df.copy()
    if source == "latest" and "StartTimeUTC" in _hot_frame:
        _hot_starts = pd.to_datetime(_hot_frame["StartTimeUTC"], utc=True, errors="coerce")
        _hot_frame = _hot_frame.loc[~(_hot_starts.notna() & _hot_starts.add(pd.Timedelta(minutes=10)).le(pd.Timestamp.now(tz="UTC")))].copy()
    if source == 'latest' and ('Forge_Version' in night_df or 'Forge_Trial_Version' in night_df):
        from forge_live import render as render_forge_moves
        render_forge_moves(st, night_df, through=_card_return_status.get("through"))
        from hot_players import scan as scan_hot
        st.info(f"🔥 Hot Players · {len(scan_hot(_hot_frame.to_dict('records'))['hot'])} priced props hit at least 7/10. Open Hot Players in the sidebar.")
    else:
        hot_players_banner(_hot_frame)
    priced_boards = rank_priced_slate(night_df)
    position_data, _position_error = _position_sog_for_day(slate_day)
    _add_position_sog_to_cards(priced_boards["Jungle"], position_data)
    featured_boards = featured_warlords(priced_boards)
    starts_by_game = _slate_start_times(night_df)
    priced_boards = _sort_slate_boards(priced_boards, slate_sort, starts_by_game)
    featured_boards = _sort_slate_boards(featured_boards, slate_sort, starts_by_game)
    priced_total = sum(len(cards) for cards in priced_boards.values())
    featured_total = sum(len(cards) for cards in featured_boards.values())
    goal_cards = goal_display_cards(priced_boards["Carry"])
    points_tier_cards = [card for card in featured_boards["Tank"]
                         if card.get("points_current_tier")]
    display_boards = {**featured_boards, "Carry": goal_cards}
    if slate_sort != "Top ranked":
        display_boards = _sort_slate_boards(display_boards, slate_sort, starts_by_game)
    display_total = sum(len(cards) for cards in display_boards.values())
    # Saved champions have independent filters, including already-started games.
    # Resolve their exact cards from the full saved day, not a filtered board.
    chosen_frame = df.loc[pd.to_datetime(df.get("Date", pd.Series(index=df.index, dtype=str)), errors="coerce").dt.strftime("%Y-%m-%d").eq(slate_day)]
    chosen_boards = rank_priced_slate(chosen_frame)
    render_battle_roster(slate_day, chosen_boards, chosen_frame, owner_access=owner_access, setting=_owner_setting)
    st.caption(f"Current view: {night_df['Game'].nunique() if 'Game' in night_df else 0} games · "
               f"{night_df['Team'].nunique() if 'Team' in night_df else 0} teams · "
               f"{len(night_df)} roster skaters · {priced_total} priced prop entries · "
               f"{sum(card['move'] is not None for card in goal_cards)} named Goal attacks · "
               f"{len(goal_cards)} total Goal cards · "
               f"{featured_total} featured prop cards, including current-season Points moves · "
               f"{len(points_tier_cards)} current-season Points 0.5 move cards. "
               "Every priced entry is in the complete slate below.")
    if display_total:
        render_markable_boards(display_boards, night_df, render=render_warlords,
                               owner_access=owner_access, setting=_owner_setting,
                               key='played_night', limit=max(map(len, display_boards.values())), icon_loader=_load_svg_icon)
        if position_data:
            st.caption(f"Jungle matchup numbers: [Shot Propz]({POSITION_SOG_URL}) current-season YTD shots allowed by position · updated {position_data['updated']}. Context only; rankings and frozen moves are unchanged.")
        elif _position_error:
            st.caption(f"Positional SOG matchup feed unavailable ({_position_error}); saved cards and moves are unaffected.")
        order_note = ("Goal cards rank by their strongest fired current-season attack" if slate_sort == "Top ranked"
                      else f"Cards are sorted by {slate_sort.lower()}")
        st.caption(f"{len(goal_cards)} named Goal attack cards. "
                   f"{featured_total-len(featured_boards['Carry'])} other featured prop cards include current-season Points moves. "
                   f"{order_note}. Move histories are not forecasts.")
    else:
        st.info(f"{priced_total} priced prop entries. No named attack fires for this slate; see the complete slate below.")

    if points_tier_cards:
        st.caption("Points .5 V6 · new Tank paths + optional Shattered Aegis. Points1.5 V5 remains unchanged. Earlier versions and other matched routes stay in Inspect.")

    with st.expander(f"Complete priced slate · {priced_total} prop entries", expanded=True):
        st.caption("Every player's displayed priced prop appears here. Book break-even % comes from the displayed odds; Move % and Later % are historical results for the named rule, not forecasts. Active roster players without model history are marked odds only and have no tested move. NHL roster membership does not confirm tonight's dressed lineup.")
        pool_tabs = st.tabs([f"{role} ({len(priced_boards[role])})" for role, *_ in CLASSES])
        for pool_tab, (role, *_rest) in zip(pool_tabs, CLASSES):
            with pool_tab:
                st.dataframe(_priced_pool_table(priced_boards[role]), hide_index=True,
                             use_container_width=True)

    if {"Opp", "Opp_Goalie_Status"}.issubset(night_df.columns):
        goalie_teams = night_df.loc[night_df["Opp"].fillna("").astype(str).str.strip().ne(""),
                                    ["Opp", "Opp_Goalie_Status"]].drop_duplicates("Opp")
        statuses = goalie_teams["Opp_Goalie_Status"].astype(str).str.casefold()
        official = int(statuses.eq("official").sum())
        reported = int(statuses.eq("confirmed").sum())
        st.caption(f"Goalie snapshot: {official} official NHL starter(s), {reported} confirmed report(s), "
                   f"{len(goalie_teams)-official-reported} provisional. Status is from the saved run; rerun near puck drop to check for changes.")

    summary, by_team, baseline_roster = baseline_audit(night_df)
    with st.expander("Baseline and historical move audit", expanded=False):
        st.caption("These tested thresholds explain the featured tier; they do not remove players from the complete priced slate above.")
        st.dataframe(summary, hide_index=True, use_container_width=True)
        tabs = st.tabs(["Goals", "Assists", "Points", "Shots"])
        for tab, prop in zip(tabs, ("Goals", "Assists", "Points", "Shots")):
            with tab:
                shown = baseline_roster.loc[baseline_roster["Prop"].eq(prop)]
                if shown.empty:
                    st.info("No priced player meets this class baseline on this slate.")
                else:
                    st.dataframe(with_matchup_times(shown.drop(columns="Prop"), df_f), hide_index=True,
                                 use_container_width=True)
    with st.expander("By team: priced → supported line → Green → baseline → named move"):
        st.dataframe(by_team, hide_index=True, use_container_width=True)

elif page == "🔥 Hot Players":
    from hot_players_ui import render as render_hot_players
    render_hot_players(df_f, allow_official=source == "latest")

elif page == "Scout Board":
    from board_move_policy import SCOUT_REVIEW_REASON, pause_reason
    from points_return_monitor import return_panel as points_scout_return_panel
    from special_return_monitor import sog_return_panel as shots_scout_return_panel
    from goal_return_monitor import RETURN_CSS

    reviewed_scout_cards = [
        card for cards in rank_priced_slate(df_f).values() for card in cards
        if card.get("move_block_reason") == SCOUT_REVIEW_REASON
    ]
    if reviewed_scout_cards:
        st.subheader("Scout only · reviewed moves")
        scout_columns = ["Player", "Team", "Game", "Line", "Over odds", "Book", "Book break-even %"]
        st.dataframe(_priced_pool_table(reviewed_scout_cards)[scout_columns], hide_index=True, width="stretch")
        record_panels = {"Points": points_scout_return_panel, "SOG": shots_scout_return_panel}
        from assist_return_monitor import return_panel as assists_scout_return_panel
        record_panels["Assists"] = assists_scout_return_panel
        for card in reviewed_scout_cards:
            panel = record_panels[card["market"]]
            entries = [
                f'<details><summary>{escape(move["name"])} · Tracking only</summary>'
                f'<p>{escape(move["rule"])}</p>{panel(move, compact=False)}</details>'
                for move in card["inspect_moves"] if pause_reason(move)
            ]
            if entries:
                with st.expander(f'Inspect · {card["player"]} · {card["market"]} {card["line"]:g}'):
                    st.html(f'<style>{RETURN_CSS}</style>' + ''.join(entries))

    with st.expander("Slate feed health and unpriced Green players", expanded=False):
        health = []
        missing_green = []
        for market, line_col, matrix_col, conf_col in (
            ("Points", "Points_Line", "Matrix_Points", "Conf_Points"),
            ("Assists", "Assists_Line", "Matrix_Assists", "Conf_Assists"),
            ("SOG", "SOG_Line", "Matrix_SOG", "Conf_SOG"),
            ("Goal", "Goal_Line", "Matrix_Goal", "Conf_Goal"),
        ):
            line = pd.to_numeric(df_f.get(line_col, pd.Series(index=df_f.index, dtype=float)), errors="coerce")
            if market == "Goal":
                line = line.fillna(pd.to_numeric(df_f.get("ATG_Line", pd.Series(index=df_f.index, dtype=float)), errors="coerce"))
            matrix = df_f.get(matrix_col, pd.Series("", index=df_f.index)).astype(str).str.strip().str.casefold()
            green = matrix.eq("green")
            unpriced = green & line.isna()
            health.append({"Market": market, "Players": len(df_f), "Lines": int(line.notna().sum()),
                           "Green": int(green.sum()), "Green without line": int(unpriced.sum())})
            for _, candidate in df_f.loc[unpriced].iterrows():
                missing_green.append({"Market": market, "Game": candidate.get("Game", ""),
                                      "Player": candidate.get("Player", ""),
                                      "Team": candidate.get("Team", ""),
                                      "Conf": candidate.get(conf_col)})
        st.dataframe(pd.DataFrame(health), width="stretch", hide_index=True)
        if missing_green:
            st.caption("These are model signals awaiting a real book line. They are not graded picks or fired moves.")
            st.dataframe(pd.DataFrame(missing_green), width="stretch", hide_index=True)
        else:
            st.caption("Every Green player in this view has a line for these markets.")




    # -------------------------
    # Board market color theme (Ninja palette)
    # Purple = Assists, Dark Blue = Points, Green = SOG, Red = Goals
    # (Board is already gated; colors are MARKET identity, not quality.)
    # -------------------------
    st.markdown("""
    <style>
      .wl-board-legend{
        display:flex; flex-wrap:wrap; gap:8px; align-items:center;
        padding:10px 12px;
        border:1px solid rgba(255,255,255,0.10);
        border-radius:14px;
        background: rgba(255,255,255,0.03);
        margin: 6px 0 10px 0;
      }
      .wl-board-pill{
        display:inline-flex; align-items:center; gap:8px;
        padding:6px 10px;
        border-radius:999px;
        border:1px solid rgba(255,255,255,0.12);
        font-size:12px;
        font-weight:800;
        letter-spacing:.2px;
      }
      .wl-board-dot{ width:10px; height:10px; border-radius:50%; display:inline-block; }

      .wl-board-card{
        font-size: 15px;

        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 16px;
        padding: 12px 14px;
        margin-bottom: 10px;
        box-shadow: 0 10px 25px rgba(0,0,0,0.35);
      }
      .wl-accent-purple{ background: rgba(168,85,247,0.18); border-left: 5px solid #a855f7; }
      .wl-accent-blue{ background: rgba(59,130,246,0.18); border-left: 5px solid #3b82f6; }
      .wl-accent-green{ background: rgba(34,197,94,0.18); border-left: 5px solid #22c55e; }
      .wl-accent-red{ background: rgba(239,68,68,0.18); border-left: 5px solid #ef4444; }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("""
      <div class="wl-board-legend">
        <span class="wl-board-pill"><span class="wl-board-dot" style="background:#a855f7"></span> Assists</span>
        <span class="wl-board-pill"><span class="wl-board-dot" style="background:#0b1b3a"></span> Points</span>
        <span class="wl-board-pill"><span class="wl-board-dot" style="background:#22c55e"></span> SOG</span>
        <span class="wl-board-pill"><span class="wl-board-dot" style="background:#ef4444"></span> Goals</span>
      </div>
    """, unsafe_allow_html=True)

    def _board_market_accent(best_market: str) -> str:
        bm0 = str(best_market or "").lower()
        if "assist" in bm0:
            return "wl-accent-purple"
        if "point" in bm0:
            return "wl-accent-blue"
        if "sog" in bm0 or "shot" in bm0:
            return "wl-accent-green"
        if "goal" in bm0:
            return "wl-accent-red"
        return ""

    # -------------------------
    # Board filters (beta polish) — presentation only
    # -------------------------

    df_board_src = df_f.copy()

    # Tier gate: STAR/ELITE only (robust; fall back if Tier_Tag is blank)
    _mask = None
    if "Tier_Tag" in df_board_src.columns:
        _t = df_board_src["Tier_Tag"].astype(str).str.upper()
        _mask = _t.str.contains("STAR") | _t.str.contains("ELITE")

    if (_mask is None or int(_mask.sum()) == 0) and "Talent_Tier" in df_board_src.columns:
        _t2 = df_board_src["Talent_Tier"].astype(str).str.upper()
        _mask = _t2.str.contains("STAR") | _t2.str.contains("ELITE")

    if (_mask is None or int(_mask.sum()) == 0) and "Tier" in df_board_src.columns:
        _t3 = df_board_src["Tier"].astype(str).str.upper()
        _mask = _t3.str.contains("STAR") | _t3.str.contains("ELITE")

    if _mask is not None:
        df_board_src = df_board_src[_mask].copy()

    best_rows = []

    for _, _r in df_board_src.iterrows():
        passing = select_all_market_rows(_r, 0, 0.0, 0, 0.0, 0.0)
        if not passing:
            continue
        for b in passing:
            # Defensive hard-enforcement (board safety net)
            _lbl = str(b.get("label","") or "").upper().strip()
            if _lbl in ("GOALS","GOAL","ATG"):
                _conf = _num(b.get("conf",0), 0)
                _line = _num(b.get("line",0), 0)
                if abs(_line - 0.5) > 1e-6 or _conf < 84:
                    continue
            rr = _r.copy()
            rr["Best_Market"] = b["label"]
            rr["Best_Conf"] = b["conf"]
            rr["Best_EV%"] = b["ev"]
            rr["Best_Model%"] = b["model"]
            rr["Best_Line"] = b["line"]
            rr["Best_Odds"] = b.get("odds", _r.get("Odds", 0))
            rr["Best_Drought"] = b["drought"]
            rr["Best_Reg_Gap10"] = b["reg_gap"]
            rr["Best_Reg_Heat10"] = b["reg_heat"]
            rr["DPS_Title"] = b.get("dps_title","")
            rr["DPS_Win"] = b.get("dps_win",0.0)
            rr["DPS_N"] = b.get("dps_n",0)
            rr["DPS_Adj"] = b.get("dps_adj",0.0)
            best_rows.append(rr)

    if not best_rows:
        st.info("No picks pass the Board gates on this tracker.")
        st.stop()

    df_board = pd.DataFrame(best_rows)
    df_b = sort_board(df_board)

    board_cols = [
        "Game",
        "Player", "Pos",
        "Tier_Tag",
        "Markets",
                "LOCK",
        "Best_Market",
        "Best_Conf",
        "🔥",
        "iXG%", "iXA%",
        "Goalie_Weak", "Opp_DefWeak",
        "Opp_Goalie", "Opp_GP", "Opp_SV", "Opp_GAA",
        "Matrix_Points", "Conf_Points", "Reg_Heat_P", "Reg_Gap_P10",
        "Matrix_SOG", "Conf_SOG", "Reg_Heat_S", "Reg_Gap_S10",
        "Matrix_Goal", "Conf_Goal", "Reg_Heat_G", "Reg_Gap_G10",
        "Matrix_Assists", "Conf_Assists", "Reg_Heat_A", "Reg_Gap_A10",
        "Line", "Odds", "Result",
    ]

    

    # Build Markets pills + best-market EV signal for Board

    

    df_b["Markets"] = df_b.apply(build_markets_pills, axis=1)

    

    _ev_lock = df_b.apply(board_best_market_ev, axis=1, result_type="expand")
    # Robustly normalize apply() output across pandas versions / empty / 1-row cases
    if isinstance(_ev_lock, pd.DataFrame):
        _c0 = _ev_lock.iloc[:, 0] if _ev_lock.shape[1] > 0 else ""
        _c1 = _ev_lock.iloc[:, 1] if _ev_lock.shape[1] > 1 else ""
    elif isinstance(_ev_lock, pd.Series):
        _c0 = _ev_lock.apply(lambda x: x[0] if isinstance(x, (list, tuple)) and len(x) > 0 else "")
        _c1 = _ev_lock.apply(lambda x: x[1] if isinstance(x, (list, tuple)) and len(x) > 1 else "")
    else:
        _c0, _c1 = "", ""
    
    df_b["EV_Signal"] = _c0
    df_b["EV_Source"] = _c1
    df_b["LOCK"] = _c1

    


    


    # === PICK SHEET (UI ONLY) ===
    st.subheader("Scout sheet · model signals")
    st.caption("This screen explores model signals. Tested class moves and historical records are on Warlords of the Night.")
    # === Board filter set (beta default) ===
    st.sidebar.subheader("Board Filters")
    market_sel = st.sidebar.multiselect("Market", ["POINTS","ASSISTS","SOG","GOALS"], default=["POINTS","ASSISTS","SOG","GOALS"], key="board_mkt_sel")
    # Lines available depend on the underlying slate (hard-restricted by market to avoid NaN/off-board lines)
    _allowed_lines = set()
    for _m in (market_sel or []):
        _allowed_lines |= set(_allowed_lines_for_market(_m) or [])
    _raw_lines = pd.unique(pd.to_numeric(df_b.get("Best_Line", pd.Series([])), errors="coerce"))
    line_vals = sorted([float(x) for x in _raw_lines if (not pd.isna(x)) and (not _allowed_lines or float(x) in _allowed_lines)])
    line_sel = st.sidebar.multiselect("Line", line_vals, default=line_vals, key="board_line_sel") if len(line_vals) else []
    max_fav_odds = int(st.sidebar.number_input("Max favorite odds (e.g. -250)", min_value=-1000, max_value=300, value=-250, step=5, key="board_max_fav"))
    q = st.sidebar.text_input("Search", value="", key="board_search").strip().lower()

    df_b_filt = df_b.copy()
    df_b_filt = df_b_filt[df_b_filt["Best_Market"].astype(str).str.upper().isin([m.upper() for m in market_sel])]
    if line_vals:
        df_b_filt = df_b_filt[pd.to_numeric(df_b_filt["Best_Line"], errors="coerce").isin(line_sel)]
    # odds filter: hide ultra-favorites (keep anything >= max_fav_odds)
    df_b_filt = df_b_filt[pd.to_numeric(df_b_filt.get("Best_Odds", df_b_filt.get("Odds", 0)), errors="coerce").fillna(0.0) >= float(max_fav_odds)]
    if q:
        df_b_filt = df_b_filt[safe_str(df_b_filt, "Player").str.lower().str.contains(q, regex=False)]

    cA, cB = st.columns(2)
    with cA:
        st.metric("Filtered signals", int(len(df_b_filt)))
    with cB:
        top_conf = pd.to_numeric(column_or(df_b_filt, "Best_Conf"), errors="coerce").max()
        st.metric("Top Conf", f"{top_conf:.0f}" if pd.notna(top_conf) else "—")


    # Model confidence ranks scout signals by default; time order is optional.
    _rank = df_b_filt.copy()
    _rank["_conf"] = pd.to_numeric(_rank.get("Best_Conf", 0), errors="coerce").fillna(0.0)
    _rank["_odds"] = pd.to_numeric(_rank.get("Best_Odds", _rank.get("Odds", 0)), errors="coerce").fillna(0.0)
    _rank = _rank.sort_values(["_conf", "_odds"], ascending=[False, False])
    _rank = _sort_slate_rows(_rank, slate_sort, slate_start_by_game)

    top_n = st.slider("Show top signals", 5, 30, 16, 1, key="board_topn")
    top = _rank.head(int(top_n)).copy()

    def _best_why(r: pd.Series) -> str:
        # UI-only: tracker exports a unified 'Why' column
        return str(r.get("Why", "") or "")
    # Render as cards (two-column grid)
    grid_left, grid_right = st.columns(2)
    for i, (_, r) in enumerate(top.iterrows()):
        side = grid_left if i % 2 == 0 else grid_right
        with side:
            player = r.get("Player","")
            game = r.get("Game","")
            tier = r.get("Tier_Tag","")
            bm = r.get("Best_Market","")
            accent = _board_market_accent(bm)
            bc = r.get("Best_Conf","")
            markets = r.get("Markets","")
            why = _best_why(r)

            # Flames are best-market regression heat (visual only; logic already exists upstream)
            bm_heat = ""
            if str(bm or "").upper().startswith("SOG"):
                bm_heat = r.get("Reg_Heat_S","")
            elif str(bm or "").upper().startswith("ASS"):
                bm_heat = r.get("Reg_Heat_A","")
            elif str(bm or "").upper().startswith("POI") or str(bm or "").upper().startswith("PTS"):
                bm_heat = r.get("Reg_Heat_P","")
            else:
                bm_heat = r.get("Reg_Heat_G","")
            flames = _flames_from_heat(bm_heat)

            best_conf = _safe_float(bc, 0.0) or 0.0
            headline = (
                f"<strong>{escape(str(player))}</strong> — {escape(str(game))} · "
                f"<strong>{escape(str(bm))}</strong> · Conf {best_conf:.0f}"
            )
            badges = escape(str(tier or ""))
            st.markdown(f"<div class='wl-board-card {accent}'>"
                        f"<div style='display:flex;justify-content:space-between;gap:10px;'>"
                        f"<div style='font-size:16px;line-height:1.2;'>{headline}</div>"
                        f"<div style='font-size:16px;white-space:nowrap;'>{badges}</div>"
                        f"</div>"
                        f"<div style='margin-top:6px;opacity:0.95;'>{markets}</div>"
                        f"</div>", unsafe_allow_html=True)

            with st.expander("Why the model flagged it", expanded=False):
                # Market-aware combat HUD (presentation only)
                mkt_raw = str(bm or "").strip().upper()
                if mkt_raw.startswith("SOG"):
                    mkt = "SOG"
                    tags = str(r.get("SOG_Why", r.get("Why","")) or "").strip()
                elif mkt_raw.startswith("POINT"):
                    mkt = "POINTS"
                    tags = str(r.get("Points_Why", r.get("Why","")) or "").strip()
                elif mkt_raw.startswith("ASSIST"):
                    mkt = "ASSISTS"
                    tags = str(r.get("Assist_Why", r.get("Why","")) or "").strip()
                elif mkt_raw.startswith("ATG"):
                    mkt = "ATG"
                    tags = str(r.get("Goal_Why", r.get("Why","")) or "").strip()
                elif mkt_raw.startswith("GOAL"):
                    mkt = "GOALS"
                    tags = str(r.get("Goal_Why", r.get("Why","")) or "").strip()
                else:
                    mkt = mkt_raw or "UNKNOWN"
                    tags = str(r.get("Why","") or "").strip()

                _why_sections_header(mkt)
                _render_why_it_fires_rich(mkt, r, tags)

    with st.expander("Full Board Table (all rows)", expanded=False):
        show_table(df_b_filt, board_cols, "Scout signals (filtered)")



# =========================
# POINTS
# =========================
elif page == "Points":

    _render_class_header("POINTS", df_f)
    st.caption("Points .5 V6 · named Tank paths + optional Shattered Aegis · healthy established moves preserved. Points1.5 retains V5; all matched routes grouped in Inspect.")

    from points15_moves_current import quote_rows as _points15_quote_rows
    df_p = attach_points_moves(_points15_quote_rows(df_f))
    df_p["_cp"] = safe_num(df_p, "Conf_Points", 0)
    df_p = df_p.sort_values(["_cp"], ascending=[False]).drop(columns=["_cp"], errors="ignore")

    st.sidebar.subheader("Points Filters")
    show_all = st.sidebar.checkbox("Include all Points matrix colors", value=False, key="show_all_points_v2")
    min_conf = st.sidebar.slider("Min Conf (Points)", 0, 100, 75, 1)
    color_pick = st.sidebar.multiselect(
        "Colors (Points)",
        ["green", "yellow", "blue", "red"],
        # Default excludes yellow (yellow was not part of the green-matrix test regime)
        default=["green", "yellow", "blue"]
    )
    require_matrix_green = st.sidebar.checkbox(
        "Require Matrix=Green (Points)",
        value=True,
        key="require_matrix_green_points",
        help="Recommended: our Points testing baseline is Matrix=Green only."
    )

    if not show_all:
        df_p = df_p[df_p["Conf_Points"].fillna(0) >= min_conf]
        if require_matrix_green and "Matrix_Points" in df_p.columns:
            df_p = df_p[df_p["Matrix_Points"].astype(str).str.strip().str.lower() == "green"]
        if "Color_Points" in df_p.columns and color_pick:
            df_p = df_p[df_p["Color_Points"].isin(color_pick)]

    df_p["Green"] = df_p["Green_Points"].map(lambda x: "🟢" if bool(x) else "")

    points_cols = [
        "Game","Player","Pos","Tier_Tag",
        "Green","LOCK",

        # --- BOOK FIRST ---
        "Points_Line","Points_Odds_Over","Points_Book",
        "Points_Primary_Source",

        # --- SIGNALS ---
        "Points_Attack","Points_Move_Record_Version","Points_Move_Record","Points_Move_Pct","Points_Sample_BE_Pct",
        "Points_Profile_Routes","Conf_Points","Conf_Points_Move","Matrix_Points",
        "Player_L20_PPP_fraction_pct","Player_L20_PPP_per60","Player_L10_TOI_sd","Current_SOG_Profile","Player_Pace_Gap_A10","Player_L5_P_2plus_pct","Player_L20_G_total",
        "Log_L10_S_per_game","Pace_Gap_P10","Goalie_GSAA_per_game","NHL_Team_Rest_days","NHL_Opp_PK_Seconds_per_opportunity","Log_L20_P_per_game","Log_L5_P_per_game","StarScore","TalentMult","EV5_TOI_per_game",
        "Log_L20_Point2plus_pct","Log_L20_PPP_hit_pct","PP_TOI_per_game",
        "Drought_G","NHL_Team_PP_G60","NHL_Opp_GA_10_PG","NHL_Opp_Goals_per_shot_allowed_pct",
        "NHL_Opp_PP_Goals_PG","Team_PP_OZ_Time_Pct","Team_EV_OZ_Rank",
        "Opp_5v5_xGA_relative_league","Team_PP_xGF_relative_league","NHL_Opp_GA_Venue_PG",
        "PP_PPO_Blend_PG","PP_Time_Blend_PG","NHL_Opp_SA_Venue_PG","team_5v5_SF60",
        "NHL_Opp_PK_Time_PG","NHL_Opp_PK_G60","NHL_Team_PK_goal_drought",

        # --- HUD MATH (core) ---
        "Assists_mu","Points_mu",
        "PPP10_total","PP_iXA60","opp_5v5_xGA60",
        # --- TIMING / STRUCTURE ---
        "REG_PRESSURE",
        "Reg_Heat_P","Reg_Gap_P10",
        "Drought_P",
        "L10_Rate_Points","L10_Diff_Points",
        "Exp_P_10","L10_P",

        # --- SUPPORT STATS (creator identity) ---
        "iXA%","PP_Points60","i5v5_points60",

        # --- ENV (context / loss-avoidance) ---
        "opp_5v5_HDCA60",
        "Opp_Goalie","Opp_GP","Opp_SV","Opp_GAA","Goalie_Weak","Opp_DefWeak",
    ]

    # Signals-first extras






    df_p["Markets"] = df_p.apply(build_markets_pills, axis=1)






    g = df_p.get("Green_Points", (df_p.get("Green","") == "🟢"))






    e = df_p["Plays_EV_Points"] if "Plays_EV_Points" in df_p.columns else pd.Series([""]*len(df_p), index=df_p.index)






    p = df_p["Points_EV%"] if "Points_EV%" in df_p.columns else pd.Series([None]*len(df_p), index=df_p.index)






    df_p["EV_Signal"] = [build_ev_signal(gg, ee, pp) for gg, ee, pp in zip(g, e, p if hasattr(p, "__iter__") else [p]*len(df_p))]

    # -------------------------
    # 🎰 Points Regression UI (label + gauge + jackpot)
    # -------------------------
    try:
        _rg = pd.to_numeric(df_p.get("Reg_Gap_P10", 0), errors="coerce").fillna(0.0)
    except Exception:
        _rg = pd.Series([0.0] * len(df_p), index=df_p.index)
    try:
        _dr = pd.to_numeric(df_p.get("Drought_P", 0), errors="coerce").fillna(0.0)
    except Exception:
        _dr = pd.Series([0.0] * len(df_p), index=df_p.index)

    def _reg_label(v: float) -> str:
        try:
            x = float(v)
        except Exception:
            x = 0.0
        if x >= float(POINTS_ENGINE_REG_GAP):
            return "🔥 REG READY"
        if x >= 1.5:
            return "🟡 REG BUILD"
        return "⚪ NO REG"

    df_p["REG_LABEL"] = [_reg_label(v) for v in _rg]
    df_p["REG_PRESSURE"] = [f"{_text_bar(v, 0.0, 8.0, 10)} {float(v):.2f}" for v in _rg]
    df_p["REG_DROUGHT"] = [
        "🎰🔥 REG+DROUGHT" if (float(rg) >= float(POINTS_ENGINE_REG_GAP) and float(dr) >= 2.0) else ""
        for rg, dr in zip(_rg, _dr)
    ]





    df_p["LOCK"] = [build_lock_badge(gg, ee) for gg, ee in zip(g, e)]
    _f = render_market_filter_bar(default_min_conf=60, key_prefix="pts")

    try:
        df_p = apply_market_filters(
            df_p,
            _f,
            green_col="Green_Points",
            ev_icon_col="Plays_EV_Points",
            conf_col="Conf_Points",
            matrix_col="Matrix_Points",
            lock_col="LOCK",
        )
    except Exception:
        pass
    if _f["greens_only"] and "Matrix_Points" in df_p.columns:
        df_p = df_p[df_p["Matrix_Points"].astype(str).str.strip().str.casefold() == "green"]
        if "Color_Points" in df_p.columns:
            df_p = df_p[df_p["Color_Points"].astype(str).str.casefold() == "green"]


    # --- DPS ranking + filters (Board-style; presentation only) ---
    df_p = add_best_proc_cols(df_p, 'POINTS')
    df_p = apply_dps_filters_ui(df_p, 'POINTS', key_prefix='pts')








    _render_class_shortlist(df_f, "Tank", expand_priced=False)

    st.markdown("---")

    show_table(df_p, points_cols, "Points View")


# =========================
# ASSISTS
# =========================
elif page == "Assists":

    _render_class_header("ASSISTS", df_f)

    df_a = df_f.copy()
    df_a["_ca"] = safe_num(df_a, "Conf_Assists", 0)
    df_a = df_a.sort_values(["_ca"], ascending=[False]).drop(columns=["_ca"], errors="ignore")

    st.sidebar.subheader("Assists Filters")
    show_all = st.sidebar.checkbox("Show all players (ignore optional filters)", value=True, key="show_all_assists")
    min_conf = st.sidebar.slider("Min Conf (Assists)", 0, 100, 80, 1)
    color_pick = st.sidebar.multiselect(
        "Colors (Assists)",
        ["green", "yellow", "blue", "red"],
        default=["green", "yellow", "blue"]
    )

    if not show_all:
        df_a = df_a[df_a["Conf_Assists"].fillna(0) >= min_conf]
        if "Color_Assists" in df_a.columns and color_pick:
            df_a = df_a[df_a["Color_Assists"].isin(color_pick)]

    df_a["Green"] = to_bool_series(column_or(df_a, "Green_Assists", False)).map(lambda x: "🟢" if x else "")
    df_a["PP_PROOF"] = to_bool_series(column_or(df_a, "Assist_PP_Proof", False)).map(lambda x: "✅" if x else "")

    # --- DPS ranking + filters (Board-style; presentation only) ---
    df_a = add_best_proc_cols(df_a, 'ASSISTS')
    df_a = apply_dps_filters_ui(df_a, 'ASSISTS', key_prefix='assists')


    # Valhalla gate columns (Assists) — matches board text
    df_a["Valhalla_OK"] = (
        (column_or(df_a, "Matrix_Assists", "").astype(str).str.strip().str.lower() == "green")
        & (safe_num(df_a, "Assists_Line", 0) == 0.5)
        & (safe_num(df_a, "Conf_Assists", 0) >= 80)
    ).map(lambda x: "✅" if bool(x) else "")

    # MAIN tier from PP_iXA60 (display)
    _pp_ix = safe_num(df_a, "PP_iXA60", 0)
    _pp_sample = safe_num(df_a, "PP_TOI_min", 0) >= 10
    df_a["PP_iXA60_Tier"] = np.select(
        [_pp_sample & (_pp_ix >= 4.2), _pp_sample & (_pp_ix >= 3.0)],
        ["ELITE", "STRONG"],
        default=""
    )

    # 🗡️ Dagger indicator (PP assist edge) — HARD GATE (recomputed every time)
    # Goal: daggers are rare and meaningful (PP1/proof-level assist edges only).
    df_a["🗡️"] = ""

    df_a.loc[assist_dagger_mask(df_a), "🗡️"] = "🗡️"

    assists_cols = [

        "Game",
        "Player", "Pos",
        "Tier_Tag",
    
        "Green",
        "Assists_Line", "Assists_Odds_Over",
        "Assists_Book",
        "Conf_Assists", "Matrix_Assists",
        "Assists_mu", "Tonight_Assists_mu", "Tonight_Assists_over_pct",
        "Tonight_Assists_Status",
        "iXA%", "Assist_Volume", "PP_iXA60", "PPP10_total",
        "i5v5_primaryAssists60", "i5v5_shotAssists60", "Assist_Volume_Source",
        "Drought_PPP",
"PP_Matchup", "PP_TOI_Pct_Game", 
        "opp_5v5_xGA60",   

       
       
        "Drought_A",
       
        
        "Reg_Heat_A", "Reg_Gap_A10", "Exp_A_10_Gap_Basis", "L10_A",
        "PP_Tier", "PP_Path", 
       

        
        "v2_player_stability",
        "Opp_Goalie", "Opp_GP", "Opp_SV",
        "Goalie_Weak", "Opp_DefWeak",

    ]

    # Signals-first extras

    df_a["Markets"] = df_a.apply(build_markets_pills, axis=1)

    g = df_a.get("Green_Assists", (df_a.get("Green","") == "🟢"))

    e = df_a["Plays_EV_Assists"] if "Plays_EV_Assists" in df_a.columns else pd.Series([""]*len(df_a), index=df_a.index)

    p = df_a["Assists_EV%"] if "Assists_EV%" in df_a.columns else pd.Series([None]*len(df_a), index=df_a.index)
    _render_class_shortlist(df_f, "Support")

    # Full table (Assists)
    show_table(df_a, assists_cols, "Assists View")
    st.caption("Assists_mu is the existing model baseline. Tonight_Assists_mu and Tonight_Assists_over_pct are separate matchup-adjusted research projections for the posted line; they are being graded and do not change moves or ranks.")
    st.caption("5v5 primary assists/60 are recorded first assists from MoneyPuck. Its current skater file has no 5v5 shot-assist field, so that column stays blank and assist volume uses NHL last-10 recorded assists when needed. These are different stats, not expected assists or predicted hit rates.")

# =========================
# SOG
# =========================
elif page == "SOG":

    _render_class_header("SOG", df_f)
    st.caption("Shot routes V3 · wired Nov 19 · steadier-minutes profiles and optional matchup buffs · strongest return-ranked move leads; other routes and archived records stay in Inspect.")

    if "Conf_SOG_Version" in df_f and df_f["Conf_SOG_Version"].eq("sog-profile-v2-2026-11-04").any():
        st.caption("SOG2.5 V3 · Green + confidence71 for player routes. Swipe, Rage, Paralysis and Overdrive are archived from leads; their original rules and records remain in Inspect. Healthy existing profiles stay active. Confidence is a player rating, not tonight’s hit probability.")
    else:
        st.caption("This saved tracker predates Shot Profile v2. Run / Refresh slate calculates the new SOG confidence.")

    st.caption("Confidence color: 67+ green, 57–66 yellow, below57 red. Matrix color is the separate shot-profile signal; green confidence alone does not fire a move.")
    if "Matrix_SOG_Version" in df_f and df_f["Matrix_SOG_Version"].eq(SOG_MATRIX_VERSION).any():
        st.caption("Shot Green v2 · original Green/Elite paths retained + shot-profile lane with iXG ≥60. All remaining matrix checks stay in place; move records use this broader group.")
    else:
        st.caption("Saved shot matrix uses the earlier gate. Run / Refresh slate to calculate Green v2 and its updated move records.")

    from sog_moves_current import attach_sog_route_context
    df_s = attach_sog_route_context(df_f)
    df_s["_cs"] = safe_num(df_s, "Conf_SOG", 0)
    df_s = df_s.sort_values(["_cs"], ascending=[False]).drop(columns=["_cs"], errors="ignore")

    st.sidebar.subheader("SOG Filters")
    show_all = st.sidebar.checkbox("Show all players (ignore optional filters)", value=True, key="show_all_sog")
    min_conf = st.sidebar.slider("Min Conf (SOG)", 0, 100, 67, 1)
    color_pick = st.sidebar.multiselect(
        "Colors (SOG)",
        ["green", "yellow", "blue", "red"],
        default=["green", "yellow", "blue"]
    )

    if not show_all:
        df_s = df_s[df_s["Conf_SOG"].fillna(0) >= min_conf]
        if "Color_SOG" in df_s.columns and color_pick:
            df_s = df_s[df_s["Color_SOG"].isin(color_pick)]

    df_s["Green"] = df_s["Green_SOG"].map(lambda x: "🟢" if bool(x) else "")

    sog_position_data = None
    if not df_s.empty and "Date" in df_s:
        sog_position_data, _ = _position_sog_for_day(str(df_s["Date"].iloc[0]))
    position_matches = [position_matchup(row.get("Team"), row.get("Game"), row.get("Pos"), sog_position_data)
                        for row in df_s.to_dict("records")]
    df_s["Opp SOG vs position/GP"] = [match["shots_per_game"] if match else None for match in position_matches]
    df_s["Opp SOG position rank"] = [match["rank"] if match else None for match in position_matches]
    df_s["Opp position GP"] = [match["gp"] if match else None for match in position_matches]

    sog_cols = [
       "Game",
       "Player", "Pos",
       "Tier_Tag",
       
       "Green",
              
       "Conf_SOG", "Matrix_SOG", "Matrix_SOG_Route",
       "SOG_Attack", "SOG_Buff", "SOG_Move_Record", "SOG_Move_Pct", "SOG_Sample_BE_Pct",
       "SOG_Fired_Profile_Routes", "SOG_Profile_Player_Log_L5_TOI_per_game",
       "SOG_Profile_Player_Log_L20_S_hit_pct", "SOG_Profile_Player_Log_L20_G_hit_pct",
       "SOG_Profile_L20_S", "SOG_Profile_Drought_G", "SOG_Opportunity_Base",
       "NHL_Opp_PK_Goal_drought",
       "Opp_PK_Seconds_Per_Opportunity", "Opp_PK_Duration_Source",

        # --- EV / Odds ---
        "SOG_Line",
        "SOG_Odds_Over",
        "SOG_Book",
        "Opp SOG vs position/GP", "Opp SOG position rank", "Opp position GP",
        "SOG_Opportunity_Matchup", "SOG_Opportunity_Coverage",
        "L20_Rate_SOG", "L40_Rate_SOG",
        "Opp_SOG_Against_L10", "TOI_Pct", "TOI_per_game", "Player_5v5_SOG_Share",
        "Opp_SOG_Against_L50", "opp_5v5_xGA60",
        "Drought_SOG", "Best_Drought",
        "Med10_SOG", "Avg5_SOG", "ShotIntent", "ShotIntent_Pct",
        "Reg_Heat_S", "Reg_Gap_S10", "Exp_S_10", "L10_S",
        "Opp_Goalie", "Opp_GP", "Opp_SV",
        "Goalie_Weak", "Opp_DefWeak",
    ]


    # Signals-first extras


    df_s["Markets"] = df_s.apply(build_markets_pills, axis=1)


    g = df_s.get("Green_SOG", (df_s.get("Green","") == "🟢"))


    e = df_s["Plays_EV_SOG"] if "Plays_EV_SOG" in df_s.columns else pd.Series([""]*len(df_s), index=df_s.index)


    p = df_s["SOG_EV%"] if "SOG_EV%" in df_s.columns else pd.Series([None]*len(df_s), index=df_s.index)


    df_s["EV_Signal"] = [build_ev_signal(gg, ee, pp) for gg, ee, pp in zip(g, e, p if hasattr(p, "__iter__") else [p]*len(df_s))]

    df_s["LOCK"] = [build_lock_badge(gg, ee) for gg, ee in zip(g, e)]
    _f = render_market_filter_bar(default_min_conf=60, key_prefix="sog")

    try:
        df_s = apply_market_filters(
            df_s,
            _f,
            green_col="Green_SOG",
            ev_icon_col="Plays_EV_SOG",
            conf_col="Conf_SOG",
            matrix_col="Matrix_SOG",
            lock_col="LOCK",
        )
    except Exception:
        pass


    # --- DPS ranking + filters (Board-style; presentation only) ---
    df_s = add_best_proc_cols(df_s, 'SOG')
    df_s = apply_dps_filters_ui(df_s, 'SOG', key_prefix='sog')

    # -------------------------
    # SOG Smash (cards) — Berserker kit (EV ignored)
    # -------------------------

    _render_class_shortlist(df_f, "Jungle")

    st.markdown("---")

    show_table(df_s, sog_cols, "SOG View")
    if sog_position_data:
        st.caption(f"Position matchup columns: [Shot Propz]({POSITION_SOG_URL}) current-season YTD · updated {sog_position_data['updated']}. Rank #1 allows the most SOG to that position. These observed team totals do not change player picks or move percentages.")
    st.caption("Opportunity SOG/game combines recorded 5v5 and PP shot rates with minutes and a modest opponent shot-volume adjustment. It is an experimental volume view, not a tested hit probability; unavailable inputs stay visible in Coverage.")


# =========================
# GOAL
# =========================
elif page == "GOALS (0.5)":

    _render_class_header("GOALS", df_f)
    st.caption("Current-season Goal attacks prioritize scoring role and recent production. Goalie stats remain matchup context and do not fire a Goal attack.")

    df_g = df_f.copy()

    # --- Odds aliasing: treat GOALS(0.5) as Anytime Goal (ATG) when Goal_* is missing ---
    for _col in ["Goal_Line", "Goal_Odds_Over", "Goal_Book"]:
        if _col not in df_g.columns:
            df_g[_col] = pd.NA

    # Coerce numeric odds/lines
    df_g["Goal_Line"] = pd.to_numeric(df_g["Goal_Line"], errors="coerce")
    df_g["Goal_Odds_Over"] = pd.to_numeric(df_g["Goal_Odds_Over"], errors="coerce")

    # Fall back from ATG_* (common BDL naming)
    if "ATG_Line" in df_g.columns:
        df_g["Goal_Line"] = df_g["Goal_Line"].fillna(pd.to_numeric(df_g["ATG_Line"], errors="coerce"))
    if "ATG_Odds_Over" in df_g.columns:
        df_g["Goal_Odds_Over"] = df_g["Goal_Odds_Over"].fillna(pd.to_numeric(df_g["ATG_Odds_Over"], errors="coerce"))

    # Book string fill: handle NaN -> empty
    gb = df_g["Goal_Book"].astype("string")
    gb = gb.fillna("").replace("nan", "").replace("None", "")
    if "ATG_Book" in df_g.columns:
        ab = df_g["ATG_Book"].astype("string").fillna("").replace("nan", "").replace("None", "")
        gb = gb.mask(gb.str.strip().eq(""), ab)
    df_g["Goal_Book"] = gb

    df_g["_goal_conf"] = safe_num(df_g, "Conf_Goal", 0)
    df_g = df_g.sort_values(["_goal_conf"], ascending=[False]).drop(columns=["_goal_conf"], errors="ignore")
    df_g["Green"] = to_bool_series(column_or(df_g, "Green_Goal", False)).map(lambda x: "🟢" if x else "")
    st.caption('Goals Moves V3 · 8 new attacks · 7 optional exact-parent buffs · healthy existing and approved .47 routes preserved · all matched records grouped in Inspect')
    goal_tracker = df_g.copy()
    goal_tracker["Goal_Profile"] = [goal_profile_score(row) for _, row in goal_tracker.iterrows()]
    _goal_v2_values = [goal_v2_values(row) for _, row in goal_tracker.iterrows()]
    for _field, _label in GOAL_V3_LABELS.items():
        goal_tracker["GoalV3_"+_field]=[v.get(_field) for v in _goal_v2_values]
        goal_tracker["GoalV4_"+_field]=[v.get(_field) for v in _goal_v2_values]
        COLUMN_LABELS["GoalV4_"+_field]=_label
        COLUMN_LABELS["GoalV3_"+_field]=_label
    for _field in ("Player_Log_L5_TOI_per_game", "Player_Log_L10_Shooting_pct", "Player_Log_L20_Goal_fraction_pct", "Player_Rebuilt_Gap_G10", "L20_A", "PP_SOG60", "i5v5_xG60"):
        goal_tracker["GoalV2_" + _field] = [v.get(_field) for v in _goal_v2_values]
    goal_tracker_moves = [_goals_carry_moves(row) for _, row in goal_tracker.iterrows()]
    goal_tracker_summaries = [goal_move_summary(moves) for moves in goal_tracker_moves]
    for column in ("Goal_Attack", "Goal_Attack_Record", "Goal_Attack_Sample_BE",
                   "Goal_All_Attacks", "Goal_Crits", "Goal_Buffs"):
        goal_tracker[column] = [summary[column] for summary in goal_tracker_summaries]

    st.sidebar.subheader("Goal Filters")
    show_all = st.sidebar.checkbox("Show all players (ignore optional filters)", value=True)
    min_conf = st.sidebar.slider("Min Goal Conf", 0, 100, 0, 1)
    color_pick = st.sidebar.multiselect(
        "Colors (Goal)",
        ["green", "yellow", "blue", "red"],
        default=["green", "yellow", "blue", "red"]
    )

    if not show_all:
        goal_conf = pd.to_numeric(df_g.get("Conf_Goal", pd.Series(np.nan, index=df_g.index)), errors="coerce").fillna(0)
        df_g = df_g[goal_conf >= min_conf]
        if "Color_Goal" in df_g.columns and color_pick:
            df_g = df_g[df_g["Color_Goal"].isin(color_pick)]

    goal_cols = [
        "Game",
        "Player", "Pos",
        "Tier_Tag",
        "Goal_Attack", "Goal_Attack_Record", "Goal_All_Attacks", "Goal_Crits", "Goal_Buffs",
        "Goal_Attack_Sample_BE", *["GoalV4_"+f for f in GOAL_V3_LABELS], *["GoalV3_"+f for f in GOAL_V3_LABELS], "Pregame_xG_L5_per_game", "GoalV2_Player_Log_L5_TOI_per_game", "GoalV2_Player_Log_L10_Shooting_pct", "GoalV2_Player_Log_L20_Goal_fraction_pct", "GoalV2_Player_Rebuilt_Gap_G10", "GoalV2_L20_A", "GoalV2_PP_SOG60", "GoalV2_i5v5_xG60", "StarScore", "Drought_G", "Drought_PPP", "TOI_Pct", "TOI_per_game", "Goal_Profile",
        "L10_S", "ShotIntent", "Points_mu", "ShotIntent_Pct", "Avg5_SOG", "L10_G",
        "team_5v5_SF60", "Opp_PK_GA60", "Team_PP_xGF60", "Pregame_xG_L5_per_game",

        # --- LINE / ODDS FIRST (bet slip view) ---
        "Goal_Line",
        "Goal_Odds_Over",
        "Goal_Book",
        "Tonight_Goal_xG", "Tonight_Goal_1plus_pct", "Tonight_Goal_Status",

        # --- SIGNALS ---
        "Green",
        
        "Conf_Goal", "Matrix_Goal",

        # --- GOALS CARRY MOVE INPUTS ---
        "Goal_mu", "Goal_Opportunity_xG", "Tonight_Goal_EV_xG", "Tonight_Goal_PP_xG",
        "Tonight_Goal_EV_factor", "Tonight_Goal_PK_factor", "Tonight_Goal_Goalie_factor",
        "Opp_PK_xGA60", "Opp_SOG_Against_L50", "opp_5v5_HDCA60",
        "TOI_per_game", "TOI_Pct", "PP_TOI_Pct", "StarScore", "Conf_SOG", "TalentMult", "Points_mu",
        "PP_iXG60", "Player_5v5_SOG_Share", "Pregame_G_L5_per_game", "L10_S", "L20_S", "L20_A",
        "Opp_SOG_Against_L10",
        "iXG%",
        "Opp_DefWeak",
        "Team_GF_Avg_L5",
        "opp_5v5_xGA60",
        "Med10_SOG",
        "Avg5_SOG",
        "ShotIntent",
        "ShotIntent_Pct",
        "Drought_G", "Best_Drought",
        "v2_defense_vulnerability", "Team_Stats_Season",

        # --- GOALIE / CONTEXT ---
        "Opp_Goalie", "Opp_Goalie_Status", "Opp_GP", "Opp_Goalie_Shots_Faced", "Opp_SV", "Opp_GAA", "Goalie_Weak",
    ]
# Signals-first extras

    df_g["Markets"] = df_g.apply(build_markets_pills, axis=1)

    g = df_g.get("Green_Goal", (df_g.get("Green","") == "🟢"))

    e = df_g["Plays_EV_ATG"] if "Plays_EV_ATG" in df_g.columns else pd.Series([""]*len(df_g), index=df_g.index)

    p = df_g["ATG_EV%"] if "ATG_EV%" in df_g.columns else pd.Series([None]*len(df_g), index=df_g.index)

    df_g["EV_Signal"] = [build_ev_signal(gg, ee, pp) for gg, ee, pp in zip(g, e, p if hasattr(p, "__iter__") else [p]*len(df_g))]

    df_g["LOCK"] = [build_lock_badge(gg, ee) for gg, ee in zip(g, e)]
    _f = render_market_filter_bar(default_min_conf=0, key_prefix="goal")

    try:
        df_g = apply_market_filters(
            df_g,
            _f,
            green_col="Green_Goal",
            ev_icon_col="Plays_EV_ATG",
            conf_col="Conf_Goal",
            matrix_col="Matrix_Goal",
            lock_col="LOCK",
        )
    except Exception:
        pass


    # --- DPS ranking + filters (Board-style; presentation only) ---
    df_g = add_best_proc_cols(df_g, 'GOALS')
    df_g = apply_dps_filters_ui(df_g, 'GOALS', key_prefix='goals')




    _render_class_shortlist(df_f, "Carry", expand_priced=False)

    st.markdown("---")

    goal_cols = list(dict.fromkeys(goal_cols))
    st.caption('Goals Moves V3 · 8 new attacks · 7 optional exact-parent buffs · healthy existing and approved .47 routes preserved · all matched records grouped in Inspect')
    show_table(goal_tracker, goal_cols, f"Goal tracker · {len(goal_tracker)} skaters")




# =========================
# POWER PLAY
# =========================
elif page == "Power Play":
    from pp_matchup_recovery import (
        needs_recovery as _pp_needs_recovery, recover_missing as _recover_pp_context,
        recover_quote_windows as _recover_pp_windows,
    )
    # Use recovered context only in the display. Keep the saved tracker for moves.
    pp_research_frame = df_f
    pp_recovery_teams = None
    if _pp_needs_recovery(df_f):
        _pp_days = pd.to_datetime(df_f["Date"], errors="coerce").dropna().dt.date.unique()
        if len(_pp_days) == 1:
            _pp_day = _pp_days[0].isoformat()
            _pp_teams = tuple(sorted(set(df_f["Team"].dropna()) | set(df_f["Opp"].dropna())))
            try:
                _pp_context = _cached_display_pk_context(_pp_day, _pp_teams)
                pp_research_frame = _recover_pp_context(df_f, _pp_day, _pp_context)
                pp_recovery_teams = _pp_context
            except Exception:
                import logging
                logging.getLogger(__name__).warning("Official PP/PK recovery failed for %s", _pp_day, exc_info=True)
                st.warning("Official PP/PK matchup data is temporarily unavailable.")
    st.subheader("⚡ Power Play · over 0.5 point")
    st.caption("Current-season PPP profiles across the original and Layer 1 routes. Strongest move leads each card; Inspect shows PPP L10, distinct routes and source windows. Tonight's PPP estimate remains experimental.")
    pp_dates = pd.to_datetime(df_f.get("Date", pd.Series(dtype=str)), errors="coerce").dropna()
    pp_slate_day = (pp_dates.max().date().isoformat() if not pp_dates.empty else
                    datetime.now(ZoneInfo("America/Chicago")).date().isoformat())
    season = season_for_day(pp_slate_day)
    team_matchup_by_team = {}
    try:
        team_stats, team_updated = _cached_moneypuck_teams(int(season[:4]))
        current_teams = team_season_rows(team_stats)
        matchups = slate_team_matchup_rows(current_teams, df_f.get("Game", pd.Series(dtype=str)).dropna())
        if matchups:
            ranks = power_play_team_ranks(current_teams)
            tracker_team_rows = (pp_research_frame.drop_duplicates("Team").set_index("Team")
                                 if "Team" in pp_research_frame.columns else pd.DataFrame())
            for matchup in matchups:
                attack_rank = ranks.get(matchup["Team"], {}).get("PP attack rank")
                pk_rank = ranks.get(matchup["Opponent"], {}).get("PK matchup rank")
                matchup["Team PP xGF rank"] = attack_rank
                matchup["Opp PK xGA rank"] = pk_rank
                team_row = (tracker_team_rows.loc[matchup["Team"]]
                            if matchup["Team"] in tracker_team_rows.index else pd.Series(dtype=object))
                opp_row = (tracker_team_rows.loc[matchup["Opponent"]]
                           if matchup["Opponent"] in tracker_team_rows.index else pd.Series(dtype=object))
                for label, column in (("Team PPO/game", "Team_PPO_PG"),
                                      ("Team PPO GP", "Team_PPO_GP"),
                                      ("Opp shorthanded/game", "Opp_PKO_PG"),
                                      ("Opp PK GP", "Opp_PKO_GP"),
                                      ("Opp PK GA/game", "Opp_PK_GA_PG"),
                                      ("PPO blend/game", "PP_PPO_Blend_PG"),
                                      ("Team PP min/game", "Team_PP_Time_PG"),
                                      ("Opp PK min/game", "Opp_PK_Time_PG"),
                                      ("PP time blend/game", "PP_Time_Blend_PG"),
                                      ("Team EV OZ time %", "Team_EV_OZ_Time_Pct"),
                                      ("Team EV OZ rank", "Team_EV_OZ_Rank"),
                                      ("Team PP OZ time %", "Team_PP_OZ_Time_Pct"),
                                      ("Team PP OZ rank", "Team_PP_OZ_Rank"),
                                      ("Opp EV DZ time %", "Opp_EV_DZ_Time_Pct"),
                                      ("Opp PK DZ time %", "Opp_PK_DZ_Time_Pct")):
                    matchup[label] = pd.to_numeric(team_row.get(column), errors="coerce")
                if pd.isna(matchup["Opp EV DZ time %"]):
                    matchup["Opp EV DZ time %"] = pd.to_numeric(
                        opp_row.get("Team_EV_DZ_Time_Pct"), errors="coerce")
                if pd.isna(matchup["Opp PK DZ time %"]):
                    matchup["Opp PK DZ time %"] = pd.to_numeric(
                        opp_row.get("Team_PK_DZ_Time_Pct"), errors="coerce")
                matchup["Team PP goal research"] = team_pp_goal_research_label(team_row)
                matchup["All PP matchup signals"] = " + ".join(team_pp_goal_research_signals(team_row)) or "—"
                matchup["Opp PK sec/opportunity"] = opponent_pk_seconds_per_opportunity(team_row)
                matchup["PP flag"] = team_pp_goal_research_flag(team_row)
                team_matchup_by_team[matchup["Team"]] = matchup
            matchup_frame = pd.DataFrame(matchups)
            front_cols = [column for column in ("Game", "Team", "Opponent", "All PP matchup signals", "PP flag", "Team PP goal research",
                                                "Opp PK sec/opportunity")
                          if column in matchup_frame.columns]
            matchup_frame = matchup_frame[front_cols + [column for column in matchup_frame.columns
                                                         if column not in front_cols]]
            with st.expander("Team PP and opponent PK numbers"):
                rank_by = st.selectbox("Sort team matchups by", (
                    "PPO blend/game", "Team PPO/game", "Opp shorthanded/game",
                    "PP time blend/game",
                    "Team PP OZ time %", "Opp PK DZ time %",
                    "Team EV OZ time %", "Opp EV DZ time %",
                    "Opp PK xGA/60", "Team PP xG-G/60", "Opp PK xGA-GA/60",
                    "Team PP xGF/60", "Team PP GF/60", "Opp PK GA/60",
                    "Opp GA/GP", "Opp 5v5 xGA/60", "Opp SOG against/GP"),
                    key="pp_team_matchup_sort")
                matchup_frame = matchup_frame.sort_values(rank_by, ascending=False, na_position="last", kind="stable")
                st.caption(f"{season} regular season · MoneyPuck updated {team_updated}. "
                           "PPO is captured with the saved slate from NHL Stats; PPO blend averages "
                           "team PPO/game and opponent times shorthanded/game. "
                           "The team PP goal research tag marks opponent PK time ≤4:30; "
                           "the visual buff adds ≤90 PK seconds/opportunity, with ≤85 marked as a smaller watch tier. "
                           "PPO ≥3.25 and opponent shorthanded ≥2.75 add research flags; "
                           "PK goals allowed ≥0.9/game is a smaller subset of the shorthanded flag. "
                           "These describe past team PP-goal results, not tonight\'s player PPP chance. "
                           "Opp PK sec/opportunity is opponent PK minutes divided by times shorthanded; "
                           "it is shown separately as team-goal research. "
                           "NHL EDGE zone time pairs your team's attacking-zone time with opponent time defending in its zone. "
                           "EV is even strength, not strictly 5v5; PP is matched with opponent PK. "
                           "These are observed pressure measures, not tested PP-point move rates. "
                           "xG−G shows chances created versus goals scored; early samples can swing.")
                st.dataframe(with_matchup_times(matchup_frame, df_f), hide_index=True, width="stretch", height=320)
            with st.expander("All teams · current-season PP and defense stats"):
                st.dataframe(pd.DataFrame(current_teams), hide_index=True, width="stretch", height=360)
        else:
            st.info("No team matchup stats are available for this slate yet.")
    except Exception as exc:
        st.warning(f"Current-season team stats are temporarily unavailable ({type(exc).__name__}).")
    with st.expander("All current-season skater logs"):
        if st.checkbox("Show all skaters", key="pp_show_skater_form"):
            _render_season_skater_form(df_f, pp_slate_day)
    pp_health = []
    for label, column in (("Player PP time/game", "PP_TOI_per_game"),
                          ("Weighted PP assists/60 (actual)", "PP_iXA60"),
                          ("Team PPO/game", "Team_PPO_PG"),
                          ("Team EV OZ time", "Team_EV_OZ_Time_Pct"),
                          ("Team PP OZ time", "Team_PP_OZ_Time_Pct"),
                          ("Opp EV DZ time", "Opp_EV_DZ_Time_Pct"),
                          ("Opp PK DZ time", "Opp_PK_DZ_Time_Pct"),
                          ("Player 5v5 OZ starts", "EV5_OZS_Pct"),
                          ("Opponent times shorthanded/game", "Opp_PKO_PG"),
                          ("Team PP xGF/60", "Team_PP_xGF60"),
                          ("Opponent PK xGA/60", "Opp_PK_xGA60"),
                          ("PP drought", "Drought_PPP"),
                          ("PP time stability", "PP_TOI_stability")):
        available = pd.to_numeric(df_f.get(column, pd.Series(index=df_f.index, dtype=float)), errors="coerce").notna().sum()
        pp_health.append({"Feed": label, "Available players": int(available), "Total players": len(df_f)})
    with st.expander("Power Play feed coverage"):
        st.dataframe(pd.DataFrame(pp_health), width="stretch", hide_index=True)
        if "PPP_Feed_Diagnostics" in df_f.columns:
            quote_health = []
            for game_name, game_rows in df_f.groupby("Game", sort=False):
                saved = game_rows["PPP_Feed_Diagnostics"].dropna()
                if saved.empty:
                    continue
                try:
                    health = json.loads(saved.iloc[0])
                    if not isinstance(health, dict):
                        continue
                    quote_health.append({"Game": game_name, "Status": health.get("status", "unknown"),
                        "Raw PPP outcomes": health.get("PPP_raw_outcomes", 0),
                        "Over 0.5 outcomes": health.get("PPP_over05_outcomes", 0),
                        "Matched players": health.get("matched_players", 0),
                        "Books": ", ".join(health.get("PPP_returned_books", [])),
                        "Regional request": health.get("regional_status", "not checked"),
                        "Explicit-book request": health.get("targeted_status", "not checked"),
                        "PPP-only recovery": health.get("recovery_status", "not checked")})
                except (TypeError, ValueError):
                    continue
            if quote_health:
                st.caption("The Odds API PPP coverage · requests and player matching, separate from hockey-stat coverage")
                st.dataframe(pd.DataFrame(quote_health), width="stretch", hide_index=True)

    # Aliases (engine naming -> app naming)
    alias_map = {
        "PP_TOI_min": "PP_TOI",
        "PP_TOI_per_game": "PP_TOI_PG",
        "PP_iP60": "PP_Points60",
    }
    for src, dst in alias_map.items():
        if dst not in df_f.columns and src in df_f.columns:
            df_f[dst] = df_f[src]

    # PP unit tag/icon
    if "PP_Role" in df_f.columns:
        def _pp_role_tag(x):
            try:
                v = int(float(x))
            except Exception:
                return "Unconfirmed"
            return "PP1" if v >= 2 else ("PP2" if v == 1 else "PP0")
        df_f["PP_UnitTag"] = df_f["PP_Role"].apply(_pp_role_tag)
        df_f["PP_Unit"] = df_f["PP_UnitTag"].map({"PP1": "🔌 PP1", "PP2": "🔋 PP2", "Unconfirmed": "Unit unconfirmed"}).fillna("")
    else:
        df_f["PP_Unit"] = ""

    ppp_quotes = priced_ppp_quotes(df_f, line_filter=0.5)
    if pp_recovery_teams and not ppp_quotes.empty:
        _recover_pp_windows(ppp_quotes, df_f, pp_recovery_teams)
        st.caption("Missing PP/PK context restored from official NHL games completed before this slate.")
    show_pp2 = st.toggle("Show PP2 players", value=False, key="pp_show_pp2")
    hidden_pp2 = int(ppp_quotes["PP unit"].eq("PP2").sum()) if not ppp_quotes.empty else 0
    if not show_pp2 and hidden_pp2:
        ppp_quotes = ppp_quotes.loc[~ppp_quotes["PP unit"].eq("PP2")].copy()
    pp_goal_research_by_team = {}
    pp_seconds_by_team = {}
    pp_minutes_by_team = {}
    pp_flag_by_team = {}
    pp_tier_by_team = {}
    pp_signals_by_team = {}
    pp_compact_by_team = {}
    for pp_record in pp_research_frame.to_dict("records"):
        pp_team = str(pp_record.get("Team") or "").upper()
        if pp_team:
            research_label = team_pp_goal_research_label(pp_record)
            research_signals = team_pp_goal_research_signals(pp_record)
            if pp_team not in pp_signals_by_team or research_signals:
                pp_signals_by_team[pp_team] = research_signals
                pp_compact_by_team[pp_team] = team_pp_goal_research_compact(pp_record)
            if pp_team not in pp_goal_research_by_team or (
                    pp_goal_research_by_team[pp_team] == "PK time unavailable"
                    and research_label != "PK time unavailable"):
                pp_goal_research_by_team[pp_team] = research_label
            seconds = opponent_pk_seconds_per_opportunity(pp_record)
            if seconds is not None:
                pp_seconds_by_team[pp_team] = seconds
            pk_minutes = pd.to_numeric(pp_record.get("Opp_PK_Time_PG"), errors="coerce")
            if pd.notna(pk_minutes):
                pp_minutes_by_team[pp_team] = format_pk_minutes_per_game(pk_minutes)
            tier = team_pp_goal_research_tier(pp_record)
            if pp_team not in pp_tier_by_team or tier:
                pp_tier_by_team[pp_team] = tier
                pp_flag_by_team[pp_team] = team_pp_goal_research_flag(pp_record)
    st.subheader(f"Priced power-play players · {len(ppp_quotes)}")
    if hidden_pp2 and not show_pp2:
        st.caption(f"{hidden_pp2} PP2 players hidden. Turn on Show PP2 players to inspect them.")
    if source == "latest":
        checked_raw = df_f.iloc[0].get("Odds_Checked_UTC") if not df_f.empty else None
        pp_checked = pd.to_datetime(checked_raw, utc=True, errors="coerce")
        if pd.notna(pp_checked):
            st.caption(f"Odds snapshot checked {pp_checked.tz_convert('America/Chicago'):%b %d, %Y at %I:%M %p} CT. "
                       "The best feed-returned Over 0.5 price is shown for each player; refresh the slate for new quotes.")
        else:
            st.caption("Odds check time was not recorded in this tracker. Confirm the price at the book.")
    if "PPP_Available_Books" in df_f.columns:
        returned_books = set()
        for raw_books in df_f["PPP_Available_Books"].dropna():
            try:
                returned_books.update(str(book) for book in json.loads(raw_books))
            except (TypeError, ValueError):
                continue
        if returned_books and "BetMGM" not in returned_books:
            st.warning("No BetMGM power-play quotes are saved for the players in this view. Check Power Play feed coverage for request or matching failures. A better price in the BetMGM app will not appear in the feed's best price.")
    if ppp_quotes.empty:
        stats_count = pd.to_numeric(df_f.get("PP_TOI_per_game", pd.Series(index=df_f.index, dtype=float)), errors="coerce").notna().sum()
        st.info(f"PP ice-time statistics are loaded for {stats_count} of {len(df_f)} players, but no matching over 0.5 PPP prices are saved in this view. "
                "Open Power Play feed coverage to distinguish an empty provider response from a failed request or unmatched player quotes.")
    else:
        pp_display_by_team = {str(record.get("Team") or "").upper(): record
                              for record in df_f.to_dict("records")}
        ppp_quotes["Opp PK %"] = ppp_quotes["Opp PK season %"]
        for display_column, tracker_column in (("StartTimeUTC", "StartTimeUTC"),
                                               ("StartTimeLocal", "StartTimeLocal")):
            ppp_quotes[display_column] = ppp_quotes["Team"].map(
                lambda team: pp_display_by_team.get(str(team).upper(), {}).get(tracker_column))
        ppp_quotes["Team PP goal research"] = ppp_quotes["Team"].map(
            lambda team: pp_goal_research_by_team.get(str(team).upper(), "PK time unavailable"))
        ppp_quotes["Opp PK sec/opportunity"] = ppp_quotes["Team"].map(
            lambda team: pp_seconds_by_team.get(str(team).upper()))
        ppp_quotes["Opp PK time/game"] = ppp_quotes["Team"].map(
            lambda team: pp_minutes_by_team.get(str(team).upper(), "—"))
        ppp_quotes["PP tier"] = ppp_quotes["Team"].map(
            lambda team: pp_tier_by_team.get(str(team).upper(), ""))
        ppp_quotes["PP flag"] = ppp_quotes["Team"].map(
            lambda team: pp_flag_by_team.get(str(team).upper(), "—"))
        ppp_quotes["PP matchup stack"] = ppp_quotes["Team"].map(
            lambda team: pp_compact_by_team.get(str(team).upper(), "—"))
        current_form = {}
        for record in df_f.to_dict("records"):
            key = (str(record.get("Team") or "").casefold(),
                   str(record.get("Player") or "").casefold())
            current_form[key] = (record.get("Form_Log"),
                                 summarize_form(record.get("Form_Log"), "PPP", 0.5))

        def _ppp_form(row):
            return current_form.get((str(row["Team"]).casefold(),
                                     str(row["Player"]).casefold()), (None, None))[1]

        def _ppp_record(form, period):
            if not form or form.get("empty"):
                return "—"
            wins, games = form[period]
            return f"{wins}/{games} · {100 * wins / games:.0f}%" if games else "—"

        ppp_quotes["Current PPP L10"] = ppp_quotes.apply(
            lambda row: _ppp_record(_ppp_form(row), "l10"), axis=1)
        ppp_quotes["Current PPP L5"] = ppp_quotes.apply(
            lambda row: _ppp_record(_ppp_form(row), "l5"), axis=1)
        ppp_quotes["Current PPP season"] = ppp_quotes.apply(
            lambda row: _ppp_record(_ppp_form(row), "season_rate"), axis=1)
        for column, key in (("Team PP xGF/60 now", "Team PP xGF/60"),
                            ("Team PP rank", "Team PP xGF rank"),
                            ("Opp PK xGA/60 now", "Opp PK xGA/60"),
                            ("Opp PK rank", "Opp PK xGA rank"),
                            ("Opp PK GA/60 now", "Opp PK GA/60"),
                            ("Team EV OZ time now", "Team EV OZ time %"),
                            ("Opp EV DZ time now", "Opp EV DZ time %"),
                            ("Team PP OZ time now", "Team PP OZ time %"),
                            ("Opp PK DZ time now", "Opp PK DZ time %")):
            ppp_quotes[column] = ppp_quotes["Team"].map(
                lambda team: team_matchup_by_team.get(str(team).upper(), {}).get(key))
        tracker_dates = pd.to_datetime(df_f["Date"], errors="coerce").dropna()
        current_usage = {}
        if not tracker_dates.empty:
            tracker_day = tracker_dates.max().date()
            season_start = tracker_day.year if tracker_day.month >= 7 else tracker_day.year - 1
            season_id = season_start * 10000 + season_start + 1
            try:
                current_usage = _cached_current_pp_usage(season_id, tracker_day.isoformat())
            except Exception:
                # A feed outage must not hide posted odds or the saved PPP game logs.
                pass
        player_ids = {}
        for record in df_f.to_dict("records"):
            try:
                player_ids[(str(record.get("Team") or "").casefold(),
                            str(record.get("Player") or "").casefold())] = int(record["Player_ID"])
            except (KeyError, TypeError, ValueError):
                continue

        def _current_pp_time(row):
            player_id = player_ids.get((str(row["Team"]).casefold(),
                                        str(row["Player"]).casefold()))
            return current_usage.get(player_id, (None, None))

        usage_values = ppp_quotes.apply(_current_pp_time, axis=1)
        ppp_quotes["Current PP min/game"] = usage_values.apply(lambda usage: usage[0])
        ppp_quotes["Current PP games"] = usage_values.apply(lambda usage: usage[1])
        current_pp_minutes = pd.to_numeric(ppp_quotes["Current PP min/game"], errors="coerce")
        saved_pp_minutes = pd.to_numeric(ppp_quotes["PP TOI/game"], errors="coerce")
        pp_minutes_for_view = current_pp_minutes.where(current_pp_minutes.notna(), saved_pp_minutes)
        from power_play_quotes import team_pp_time_share_pct
        ppp_quotes["PP TOI/game"] = pp_minutes_for_view
        ppp_quotes["Team PP time share %"] = ppp_quotes.apply(
            lambda row: team_pp_time_share_pct(row.get("PP TOI/game"),
                pp_display_by_team.get(str(row["Team"]).upper(), {}).get("Team_PP_Time_PG")), axis=1)
        ppp_quotes["PP usage status"] = pp_minutes_for_view.apply(
            lambda minutes: "PP time unavailable" if pd.isna(minutes) else
            "No recorded PP ice time" if minutes <= 0 else "Recorded PP ice time")
        assist_cards = {
            (card["team"].casefold(), card["player"].casefold()): card
            for card in rank_priced_slate(df_f).get("Support", [])
        }

        def _assist_crosscheck(row):
            card = assist_cards.get((str(row["Team"]).casefold(), str(row["Player"]).casefold()))
            if card is None:
                return "No priced assist card"
            if not card.get("baseline_rule"):
                return "No assist baseline"
            moves = [move for move in card.get("moves", [])
                     if int(move.get("picks", 0)) > 0
                     and int(move.get("wins", 0)) / int(move["picks"]) >= 0.5]
            if not moves:
                return "Assist Green only"
            move = max(moves, key=lambda item: (int(item["wins"]) / int(item["picks"]), int(item["picks"])))
            return f'{move["name"]} · {move["wins"]}/{move["picks"]} assists'

        ppp_quotes["Assists cross-check"] = ppp_quotes.apply(_assist_crosscheck, axis=1)
        pp_boost_by_player = {
            (str(record.get("Team") or "").casefold(),
             str(record.get("Player") or "").casefold()):
            str(record.get("PP_BOOST") or "").strip().upper()
            for record in df_f.to_dict("records")
        }
        ppp_quotes["PP boost"] = ppp_quotes.apply(
            lambda row: pp_boost_by_player.get(
                (str(row["Team"]).casefold(), str(row["Player"]).casefold())) == "ON",
            axis=1)
        ppp_quotes["_pp1"] = ppp_quotes["PP unit"].eq("PP1").astype(int)
        ppp_quotes["_current_usage"] = pd.to_numeric(
            ppp_quotes["Current PP min/game"], errors="coerce").fillna(-1)
        ppp_quotes["_team_pp_share"] = pd.to_numeric(
            ppp_quotes["Team PP time share %"], errors="coerce").fillna(-1)
        ppp_quotes["_research_count"] = pd.to_numeric(
            ppp_quotes["PP research count"], errors="coerce").fillna(-1)
        ppp_quotes["_has_pp_time"] = ppp_quotes["PP usage status"].eq("Recorded PP ice time")
        ppp_quotes["_pp_minutes_tier"] = pd.to_numeric(
            ppp_quotes["PP TOI/game"], errors="coerce").ge(3.25)
        ppp_quotes = ppp_quotes.sort_values(
            ["_has_pp_time", "_pp1", "_pp_minutes_tier", "_research_count",
             "_team_pp_share", "_current_usage"],
            ascending=[False, False, False, False, False, False], kind="stable")
        ppp_quotes["PP rank"] = range(1, len(ppp_quotes) + 1)
        ppp_quotes = _sort_slate_rows(ppp_quotes, slate_sort, slate_start_by_game)
        ppp_quotes["Best feed price"] = ppp_quotes.apply(
            lambda row: f'{int(row["Over odds"]):+d} · {row["Book"]}', axis=1)
        pp_sort_label = ("Research order: recorded PP ice time, PP1, 3.25+ PP minutes/game, player signals, then PP time share" if slate_sort == "Top ranked"
                         else f"Sorted by {slate_sort.lower()}")
        st.caption(f"{pp_sort_label}. PP1 follows DailyFaceoff's projected unit when a complete lineup is available; otherwise it is inferred from season PP usage. Projected units can change. The four player signals require PP on-ice xG/game ≥0.55 and count observed PP assists/game ≥0.15, actual PP points/60 ≥4.5, PPP L10 ≥4, and PPP drought ≤1. Missing inputs stay ungraded. The team matchup flag is shared by teammates; this research order is not a predicted PPP chance.")
        team_options = ["All teams"] + sorted(ppp_quotes["Team"].dropna().unique().tolist())
        selected_team = st.selectbox("Team", team_options, key="pp_team")
        team_quotes = (ppp_quotes if selected_team == "All teams" else
                       ppp_quotes.loc[ppp_quotes["Team"].eq(selected_team)]).copy()
        pp_view = team_quotes.loc[team_quotes["_has_pp_time"]].copy()
        without_pp_time = team_quotes.loc[~team_quotes["_has_pp_time"]].copy()
        if without_pp_time.empty:
            st.caption("All priced players shown have recorded PP ice time this season.")
        else:
            with st.expander(f"No recorded PP ice time or PP time unavailable · {len(without_pp_time)}"):
                st.dataframe(with_matchup_times(without_pp_time[["Player", "Team", "Game", "PP unit",
                                               "PP usage status", "Best feed price"]], df_f),
                             hide_index=True, width="stretch")
        if pp_view.empty:
            st.info("No priced players with recorded PP ice time in this team view. Check the separate list above.")
            pp_view = without_pp_time
        display_quotes = pp_view[["PP rank", "Player", "PP on-ice xG/game", "PP on-ice xG/game L5", "PP on-ice xG/game L10",
                                  "PP matchup stack",
                                  "Best feed price", "Game", "Opp PK %", "Opp PK xGA/60 now", "PP unit",
                                  "PP TOI/game", "PP research signals",
                                  "Team PP xGF/60 now",
                                  "Opp PK time/game", "Opp PK sec/opportunity",
                                  "PP boost", "Current PPP L5",
                                  "PPP drought (games)",
                                  "Tonight PPP mean", "Tonight PPP 1+ %",
                                  "Team PP time share %",
                                  "PP shooter xG/game"]].rename(columns={
                                      "PP rank": "Research order",
                                      "PP shooter xG/game": "PP iXG/game",
                                      "PP research signals": "Player signals",
                                      "Best feed price": "Best price",
                                      "Team PP xGF/60 now": "Team PP xGF/60",
                                      "Opp PK xGA/60 now": "Opp PK xGA/60",
                                      "Current PPP L5": "PPP L5",
                                      "PPP drought (games)": "PPP drought",
                                      "PP TOI/game": "PP min/game",
                                      "Team PP time share %": "Team PP time %",
                                      "PP boost": "Boost",
                                  })
        display_quotes = with_matchup_times(display_quotes, df_f)
        display_quotes["Opp PK %"] = pd.to_numeric(display_quotes["Opp PK %"], errors="coerce").round(1)
        display_quotes["Boost"] = display_quotes["Boost"].map({True: "ON", False: "—"})
        display_quotes["PPP drought"] = pd.to_numeric(
            display_quotes["PPP drought"], errors="coerce").astype("Int64")
        display_quotes["PP min/game"] = pd.to_numeric(
            display_quotes["PP min/game"], errors="coerce").round(1)
        for column, digits in (("PP on-ice xG/game", 3), ("PP on-ice xG/game L5", 3), ("PP on-ice xG/game L10", 3), ("PP iXG/game", 3),
                               ("Team PP xGF/60", 2), ("Opp PK xGA/60", 2)):
            display_quotes[column] = pd.to_numeric(
                display_quotes[column], errors="coerce").round(digits)
        display_quotes["Team PP time %"] = pd.to_numeric(
            display_quotes["Team PP time %"], errors="coerce").round(1)
        def _pp_research_flag_color(value):
            flag = str(value)
            if "💥" in flag:
                return "background-color:#633c10;color:#fff0bd;font-weight:800"
            if "✨" in flag:
                return "background-color:#42305f;color:#f2deff;font-weight:800"
            if "⚡" in flag:
                return "background-color:#193d53;color:#c9efff;font-weight:800"
            return ""

        # Keep the research table first; approved compact matching cards follow it.
        from pp_cards import rank_pp_cards,render_pp_cards
        pp_spell_cards=rank_pp_cards(df_f,pp_view)
        pp_spell_art={v:_character_uri('Support',v) for v in ('Arcanist','Runesmith','Stormcaller')}
        def _pp_spell_cards(controls):
            return render_pp_cards(pp_spell_cards,pp_spell_art,row_controls=controls) if pp_spell_cards else '<p>No current PP moves match this view. All priced research rows remain in the table above.</p>'
        st.caption("Click any column heading to sort low to high; click again to reverse it.")
        render_markable_pp_table(pp_view.to_dict("records"), df_f, pp_signals_by_team,
                                 render=render_power_play_quotes_table,
                                 owner_access=owner_access, setting=_owner_setting,
                                 key='played_pp_table',cards_renderer=_pp_spell_cards)
        with st.expander("Detailed sortable PP columns"):
            st.dataframe(display_quotes.style.map(_pp_research_flag_color, subset=["PP matchup stack"]),
                         hide_index=True, width="stretch")
        st.caption("Team PP matchup signals are listed top to bottom beside each player; + marks an added matching condition. "
                   "These 2026–27 team PP-goal records are through Nov 19 (updated Nov 20). "
                   "The rates are overlapping historical samples, not tonight's player PPP chances. "
                   "PP on-ice xG/game is the team's expected goals while that player is on the ice, per game. "
                   "PP iXG/game is the player's own observed power-play expected goals per game. "
                   "Team PP xGF/60 and Opp PK xGA/60 describe the current-season matchup shared by teammates. "
                   "Opp PK time/game is the opponent's pregame season average shown as minutes:seconds. "
                   "⚡ Team PP goal research marks opponents averaging ≤4:30 PK time/game. "
                   "✨ adds ≤90 PK seconds/opportunity; 💥 marks the smaller ≤85-second watch tier. "
                   "Opportunity and PK goals-allowed tags are pregame team context; "
                   "these are historical team-goal patterns, not a player's chance of a PP point. "
                   "Opp PK sec/opportunity is a separate team-goal research stat.")
        player_options = [f'{row.Player} · {row.Team} · {matchup_label(row.Game, row.StartTimeUTC, row.StartTimeLocal)}'
                          for row in pp_view.itertuples(index=False)]
        selected_player = st.selectbox("Open player power play log", player_options,
                                       key=f"pp_player_log_{selected_team}")
        selected = pp_view.iloc[player_options.index(selected_player)]
        form_log, selected_form = current_form.get(
            (str(selected["Team"]).casefold(), str(selected["Player"]).casefold()),
            (None, None))
        st.html(render_power_play_form({
            "player": selected["Player"], "game": matchup_label(selected["Game"], selected.get("StartTimeUTC"), selected.get("StartTimeLocal")),
            "odds": selected["Over odds"], "book": selected["Book"],
            "form_log": form_log, "form_season": selected_form.get("season") if selected_form else None,
            "team_pp_rank": selected["Team PP rank"],
            "pp_rank": selected["PP rank"],
            "pp_unit": selected["PP unit"],
            "pp_research": selected["PP research signals"],
            "pp_player_signal_details": selected["PP player signal details"],
            "pp_onice_xg_game": selected["PP on-ice xG/game"],
            "pp_ixg_game": selected["PP shooter xG/game"],
            "team_pp_xgf60": selected["Team PP xGF/60 now"],
            "opp_pk_rank": selected["Opp PK rank"],
            "opp_pk_xga60": selected["Opp PK xGA/60 now"],
            "opp_pk_ga60": selected["Opp PK GA/60 now"],
            "opp_pk_time_pg": selected["Opp PK time/game"],
            "ppp_l10": selected["Current PPP L10"],
            "ppp_drought": selected["PPP drought (games)"],
            "team_research_flag": selected["PP flag"],
            "team_research_tier": selected["PP tier"],
            "team_research_signals": pp_signals_by_team.get(str(selected["Team"]).upper(), []),
        }))
        if pd.notna(selected["Current PP min/game"]):
            usage_note = (f'{selected["Current PP min/game"]:.1f} PP min/game this season '
                          f'({int(selected["Current PP games"])} games)')
        elif pd.notna(selected["PP TOI/game"]):
            usage_note = f'{selected["PP TOI/game"]:.1f} PP min/game this season (saved slate)'
        else:
            usage_note = "Current-season PP minutes unavailable"
        share_note = (f'{selected["Team PP time share %"]:.1f}% of team PP time (season-average estimate)'
                      if pd.notna(selected["Team PP time share %"]) else
                      'Team PP time share unavailable')
        st.caption(f'Book break-even {selected["Book break-even %"]:.1f}% · '
                   f'{usage_note} · {share_note} · {selected["PP unit"]}')
        ev_pressure = (f'Team EV OZ {selected["Team EV OZ time now"]:.1f}% · '
                       f'Opp EV DZ {selected["Opp EV DZ time now"]:.1f}%'
                       if pd.notna(selected.get("Team EV OZ time now"))
                       and pd.notna(selected.get("Opp EV DZ time now")) else "")
        pp_pressure = (f'Team PP OZ {selected["Team PP OZ time now"]:.1f}% · '
                       f'Opp PK DZ {selected["Opp PK DZ time now"]:.1f}%'
                       if pd.notna(selected.get("Team PP OZ time now"))
                       and pd.notna(selected.get("Opp PK DZ time now")) else "")
        if ev_pressure or pp_pressure:
            st.caption(" | ".join(part for part in (ev_pressure, pp_pressure) if part)
                       + " · NHL EDGE current-season zone time")
        zone_parts = []
        if pd.notna(selected.get("5v5 OZ starts %")):
            oz_starts = selected.get("5v5 OZ starts")
            dz_starts = selected.get("5v5 DZ starts")
            count = (f' ({int(oz_starts)} OZ / {int(oz_starts + dz_starts)} OZ+DZ starts)'
                     if pd.notna(oz_starts) and pd.notna(dz_starts) else "")
            zone_parts.append(f'5v5 OZ starts {selected["5v5 OZ starts %"]:.1f}%{count}')
        for label, key in (("Team EV OZ time", "Team EV OZ time %"),
                           ("Team PP OZ time", "Team PP OZ time %")):
            if pd.notna(selected.get(key)):
                zone_parts.append(f'{label} {selected[key]:.1f}%')
        if zone_parts:
            st.caption(" · ".join(zone_parts) + " · current season, observed")
        if pd.notna(selected.get("Tonight PPP 1+ %")):
            st.caption(f'Tonight research projection: {selected["Tonight PPP mean"]:.2f} expected PPP · '
                       f'{selected["Tonight PPP 1+ %"]:.1f}% for 1+ · observed-assist proxy, uncalibrated')
        if pd.notna(selected.get("PP on-ice xG/game")):
            st.caption(f'Observed PP opportunity: {selected["PP on-ice xG/game"]:.2f} team xG/game while on ice')
        observed_prices = format_ppp_book_prices(selected.get("Book prices"))
        if observed_prices:
            st.caption(f'Captured over 0.5 book prices: {observed_prices}')
        with st.expander("How to read these numbers"):
            st.markdown("- **Research order** separates players with recorded PP ice time, then puts inferred PP1 first, 3.25+ saved PP minutes/game next, followed by the four player signals and PP time share. It is a scouting order, not a calibrated hit probability.\n- **Player signals** counts four historical research conditions after PP on-ice xG/game ≥0.55. Missing data remains ungraded; 4/4 was 31/59 on seven settled slate dates, against 33.5% average book break-even. That past result is not tonight's chance.\n- **Team matchup flag** marks the opponent PK research condition. Teammates share it; player PP role and signals separate them. **Boost** is an unvalidated usage and matchup tag.\n- **PPP L5** is the player's credited power-play points in completed regular-season games against over 0.5. It is a record, not a forecast.\n- **PPP drought** counts consecutive completed games without a PP point, up to the last 10. Zero means a PP point in the most recent game; one means the player missed last game.\n- **Tonight PPP 1+ %** is an experimental, uncalibrated estimate. **Book break-even %** is the rate required by the posted price.\n- **PP min/game** is season power-play ice time per completed game. **PP unit** follows a complete DailyFaceoff projected lineup when available; otherwise it is inferred from recorded PP usage. It is not a confirmed game unit.")

    with st.expander("Detailed PP stats and filters"):
        unit_options = ["PP1", "Unconfirmed"] + (["PP2"] if show_pp2 else [])
        unit_sel = st.multiselect("PP unit", unit_options,
                                  default=unit_options,
                                  key=f"pp_unit_sel_{'all' if show_pp2 else 'no_pp2'}")
        min_pp_toi = st.slider("Min PP TOI / game (stats season)", 0.0, 10.0, 1.0, 0.25, key="pp_min_toi")
        min_ppp_drought = st.slider("Min PPP drought (games)", 0, 12, 0, 1, key="pp_min_ppp_drought")
        tier_opts = ["A", "B", "C"] if "PP_Tier" in df_f.columns else []
        tier_sel = st.multiselect("PP Tier", tier_opts, default=tier_opts, key="pp_tier_sel") if tier_opts else []
        path_opts = ["Shooter", "Distributor", "Hybrid", "Passenger"] if "PP_Path" in df_f.columns else []
        path_sel = st.multiselect("PP Path", path_opts, default=path_opts, key="pp_path_sel") if path_opts else []


        df_pp = df_f.copy()
        if "PP_UnitTag" in df_pp.columns:
            df_pp = df_pp[df_pp["PP_UnitTag"].isin(unit_sel)]

        if "PP_TOI_PG" in df_pp.columns:
            df_pp = df_pp[pd.to_numeric(df_pp["PP_TOI_PG"], errors="coerce").fillna(0.0) >= float(min_pp_toi)]

        if "Drought_PPP" in df_pp.columns:
            df_pp = df_pp[pd.to_numeric(df_pp["Drought_PPP"], errors="coerce").fillna(0).astype(int) >= int(min_ppp_drought)]
        if "PP_Tier" in df_pp.columns and tier_sel:
            df_pp = df_pp[df_pp["PP_Tier"].astype(str).str.upper().isin([t.upper() for t in tier_sel])]
        if "PP_Path" in df_pp.columns and path_sel:
            df_pp = df_pp[df_pp["PP_Path"].astype(str).isin(path_sel)]


        sort_cols = [c for c in ["PP_TOI_PG", "PP_ActualPoints60", "Drought_PPP"] if c in df_pp.columns]
        if sort_cols:
            df_pp = df_pp.sort_values(sort_cols, ascending=[False] * len(sort_cols))

        pp_cols = [
            "Game", "Player", "Pos", "Team", "Opp", "Tier_Tag", "PP_Unit",
            "PP_TOI_PG", "PP_TeamShare_pct", "PP_Tier", "PP_Path", "PP_BOOST",
            "PP_TOI_Pct", "PP_TOI_min", "PP_Points60", "PP_ActualPoints60", "PP_iXG60", "PP_iXA60",
            "Team_PP_xGF60", "Opp_PK_xGA60",
            "PP_OnIce_xG_per_game", "PP_OnIce_xG_L5_per_game", "PP_OnIce_xG_L10_per_game", "PP_OnIce_xG_L5_Games", "PP_OnIce_xG_L10_Games", "PP_OnIce_xG_Recent_SourceDate", "PP_iXG_per_game", "PPP10_total", "Drought_PPP",
        ]
        show_table(df_pp, pp_cols, "Power Play (5v4) — Usage, production, matchup, PPP drought")
        st.caption("Weighted PP assists/60 is observed assist production, not expected assists. The involvement rate is a legacy proxy used by historical moves; check PP minutes before trusting an early-season rate.")


elif page == "🧪 Dagger Lab":
    st.subheader("🧪 Dagger Lab")
    st.caption("Explain *why* the 🗡️ shows up — role, stability, environment, and creation. This page is diagnostic only (does not change EV).")

    # Focus on players with any dagger context available
    df_lab = df_f.copy()

    # Build dagger icon (HARD GATE) — recompute every time (ignore any 🗡️ column in CSV)
    df_lab["🗡️"] = ""

    df_lab.loc[assist_dagger_mask(df_lab), "🗡️"] = "🗡️"

    # Prefer listing dagger candidates first
    sort_cols = []
    if "🗡️" in df_lab.columns: sort_cols.append("🗡️")
    if "Assist_Dagger" in df_lab.columns: sort_cols.append("Assist_Dagger")
    if "PP_BOOST" in df_lab.columns: sort_cols.append("PP_BOOST")
    if sort_cols:
        df_lab = df_lab.sort_values(by=[c for c in sort_cols if c in df_lab.columns], ascending=[False]*len(sort_cols))

    # Player selector (Game context helps)
    label_col = "Player" if "Player" in df_lab.columns else df_lab.columns[0]
    game_col = "Game" if "Game" in df_lab.columns else None
    def _lab_label(r):
        name = str(r.get(label_col, "")).strip()
        game = str(r.get(game_col, "")).strip() if game_col else ""
        pp_tier = str(r.get("PP_Tier", "")).upper().strip()

        tier_tag = f"[PP {pp_tier}]" if pp_tier and pp_tier not in {"NAN", "NONE"} else  "[PP ?]"

        if game_col:
            return f"{name} {tier_tag}  —  {game}"
        return f"{name} {tier_tag}"


    options = df_lab.apply(_lab_label, axis=1).tolist()
    if not options:
        st.warning("No rows loaded.")
    else:
        pick = st.selectbox("Select a player", options, index=0)
        idx = options.index(pick)
        r = df_lab.iloc[idx]

        # Core fields (safe pulls)
        def g(col, default=None):
            return r.get(col, default) if col in r.index else default

        # Display helpers: convert numpy types / NaN to clean primitives for UI
        def _disp(v):
            if v is None:
                return ""
            try:
                if pd.isna(v):
                    return ""
            except Exception:
                pass
            try:
                import numpy as _np
                if isinstance(v, _np.generic):
                    v = v.item()
            except Exception:
                pass
            return v

        # Back-compat: derive PP fields if missing from the tracker
        if "PP_Tier" not in df_lab.columns and "PP_Role" in df_lab.columns:
            def _pp_tier(v):
                try:
                    x = int(float(v))
                except Exception:
                    return ""
                return "A" if x >= 2 else ("B" if x == 1 else "C")
            df_lab["PP_Tier"] = df_lab["PP_Role"].apply(_pp_tier)

        if "PP_Path" not in df_lab.columns and ("PP_iXG60" in df_lab.columns or "PP_iXA60" in df_lab.columns):
            def _pp_path_row(rr):
                try:
                    role = int(float(rr.get("PP_Role", 0) or 0))
                except Exception:
                    role = 0
                if role <= 0:
                    return "Passenger"
                ixg = pd.to_numeric(rr.get("PP_iXG60", np.nan), errors="coerce")
                ixa = pd.to_numeric(rr.get("PP_iXA60", np.nan), errors="coerce")
                tot = (0.0 if pd.isna(ixg) else float(ixg)) + (0.0 if pd.isna(ixa) else float(ixa))
                if tot <= 0:
                    return "Passenger"
                share = (ixg / tot)
                if share >= 0.60:
                    return "Shooter"
                if share <= 0.40:
                    return "Passer"
                return "Balanced"
            df_lab["PP_Path"] = df_lab.apply(_pp_path_row, axis=1)

        if "PP_TeamShare_pct" not in df_lab.columns and "PP_TOI_Pct_Game" in df_lab.columns:
            df_lab["PP_TeamShare_pct"] = pd.to_numeric(df_lab["PP_TOI_Pct_Game"], errors="coerce")

        if "PP_Env_Score" not in df_lab.columns and "PP_Matchup" in df_lab.columns:
            df_lab["PP_Env_Score"] = pd.to_numeric(df_lab["PP_Matchup"], errors="coerce").fillna(50.0)

        if "PP_BOOST" not in df_lab.columns and ("PP_Tier" in df_lab.columns):
            def _boost(rr):
                t = str(rr.get("PP_Tier","")).upper().strip()
                s = pd.to_numeric(rr.get("PP_TeamShare_pct", np.nan), errors="coerce")
                e = pd.to_numeric(rr.get("PP_Env_Score", np.nan), errors="coerce")
                if t == "A" and pd.notna(s) and pd.notna(e) and s >= 20.0 and e >= 60.0:
                    return "ON"
                if t == "B" and pd.notna(s) and pd.notna(e) and s >= 17.5 and e >= 62.0:
                    return "ON"
                return ""
            df_lab["PP_BOOST"] = df_lab.apply(_boost, axis=1)

        # Re-pull the picked row after back-compat mutations
        r = df_lab.iloc[idx]

        st.markdown(f"### {g('Player','(player)')}  {g('Team','')} vs {g('Opp','')}  —  {g('Game','')}")
        cols = st.columns(5)
        cols[0].metric("🗡️", g("🗡️",""))
        cols[1].metric("Assist Dagger", g("Assist_Dagger", None))
        cols[2].metric("PP Tier", g("PP_Tier", ""))
        cols[3].metric("PP Path", g("PP_Path", ""))
        cols[4].metric("PP Boost", g("PP_BOOST", None))

        # Build a non-binding "Dagger Strength" explainer score (0–100)
        base_conf = _safe_float(g("Conf_Assists", 0), 0.0)
        pp_env = _safe_float(g("PP_Env_Score", 50), 50.0)
        # No game-level PP usage variability is in this tracker. Use a neutral
        # input in this display-only score until real stability data exists.
        stab = _safe_float(g("PP_TOI_stability", 50), 50.0)
        share = _safe_float(g("PP_TeamShare_pct", g("PP_TOI_Pct_Game", 0)), 0.0)
        tier = str(g("PP_Tier","C") or "C").upper().strip()

        tier_bonus = {"A": 20.0, "B": 10.0, "C": 0.0}.get(tier, 0.0)
        # Normalize base_conf roughly 0–100 (your confs are already 0–100)
        strength = 0.40*base_conf + 0.20*pp_env + 0.15*stab + 0.15*min(100.0, share*4.0) + 0.10*tier_bonus
        strength = max(0.0, min(100.0, round(strength, 1)))

        st.markdown("#### Dagger Strength (explain-only)")
        st.progress(float(strength)/100.0)
        st.caption(f"Strength: **{strength}/100** — for explanation only (does not feed EV).")
        if pd.isna(g("PP_TOI_stability")):
            st.caption("PP usage stability is unavailable; this display score uses a neutral value.")

        # Breakdown cards
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Base Proof")
            st.write({
                "Conf_Assists": _disp(g("Conf_Assists")),
                "Matrix_Assists": _disp(g("Matrix_Assists")),
                "Assist_ProofCount": _disp(g("Assist_ProofCount")),
                "Assist_Why": _disp(g("Assist_Why")),
            })
        with c2:
            st.markdown("#### PP Layer")
            st.write({
                "PP_Tier": _disp(g("PP_Tier")),
                "PP_Path": _disp(g("PP_Path")),
                "PP_TeamShare_pct": _disp(g("PP_TeamShare_pct")),
                "PP_TOI_Pct_Game": _disp(g("PP_TOI_Pct_Game")),
                "PP_Env_Score": _disp(g("PP_Env_Score")),
                "PP_Matchup": _disp(g("PP_Matchup")),
                "Weighted PP assists/60 (actual)": _disp(g("PP_iXA60")),
                "PP_BOOST": _disp(g("PP_BOOST")),
            })

        st.markdown("#### Quick read")
        msgs = []
        if tier in ("A","B"):
            msgs.append(f"PP role: **Tier {tier}** (real contributor).")
        else:
            msgs.append("PP role: **Tier C** (passenger / cosmetic).")

        path = str(g("PP_Path","Passenger") or "Passenger")
        if path == "Shooter":
            msgs.append("PP Path: **Shooter** (goals/SOG skew).")
        elif path == "Distributor":
            msgs.append("PP Path: **Distributor** (assists skew).")
        elif path == "Hybrid":
            msgs.append("PP Path: **Hybrid** (assists + goals).")
        else:
            msgs.append("PP Path: **Passenger** (low PP usage impact).")
        if pp_env >= 65:
            msgs.append("Environment: **favorable PP scoring matchup**.")
        elif pp_env <= 40:
            msgs.append("Environment: **tough PP scoring matchup**.")
        else:
            msgs.append("Environment: **neutral**.")
        if stab >= 65:
            msgs.append("Deployment: **stable PP minutes**.")
        elif stab <= 40:
            msgs.append("Deployment: **coach blender risk**.")
        if bool(g("Assist_PP_Proof", False)):
            msgs.append("🗡️ Trigger: **ON** (PP assist proof passed).")
        else:
            msgs.append("🗡️ Trigger: **OFF** (didn't meet proof gates).")
        st.write(" ".join(msgs))



elif page == "🪜 Ladder Alerts":
    st.subheader("🪜 Ladder Alerts")
    st.caption("Scan Top-K alt lines (BDL) starting from each player’s baseline line. Use presets to go from normal ladders (2.5→3.5) to rare ‘nuclear’ rungs.")
    legend_signals()

    # Use the filtered slate (sidebar filters apply)
    df_calc = df_f.copy()

    # Market first (so presets can set sane defaults)
    cA, cB, cC, cD, cE = st.columns([1.0, 1.0, 1.0, 1.2, 1.0])
    with cA:
        ladder_market = st.selectbox("Market", ["SOG", "Points", "Assists", "Goal"], index=0, key="ladder_market")

    preset = st.selectbox(
        "Preset",
        ["Baseline+", "Standard", "Elite Volume", "Nuclear"],
        index=1,
        key="ladder_preset",
        help="Baseline+ starts at the player's mainline. Standard/Elite/Nuclear are higher-rung scans (rare-volume modes).",
    )

    # Per-market baseline defaults (most of the slate lives here)
    base_defaults = {"SOG": 2.5, "Points": 1.5, "Assists": 0.5, "Goal": 0.5}
    base_line_default = float(base_defaults.get(ladder_market, 1.5))

    # Preset thresholds
    if preset == "Baseline+":
        _min_line, _min_ev, _min_model = base_line_default, 6.0, 10.0
    elif preset == "Standard":
        _min_line, _min_ev, _min_model = max(base_line_default, 3.5 if ladder_market == "SOG" else base_line_default), 8.0, 12.0
    elif preset == "Elite Volume":
        _min_line, _min_ev, _min_model = max(base_line_default, 5.5), 10.0, 10.0
    else:
        _min_line, _min_ev, _min_model = max(base_line_default, 7.5), 6.0, 10.0

    with cB:
        min_line = st.number_input("Min line", value=float(_min_line), step=0.5, key="ladder_min_line_v2")
    with cC:
        min_ev = st.number_input("Min EV%", value=float(_min_ev), step=0.5, key="ladder_min_ev_v2")
    with cD:
        min_model = st.number_input("Min Model%", value=float(_min_model), step=0.5, key="ladder_min_model_v2")
    with cE:
        start_from_baseline = st.checkbox("Start at baseline", value=True, key="ladder_start_baseline")

    # Detect how many ladders we actually have (up to 8)
    max_k = 0
    for k in range(8, 0, -1):
        if f"BDL_{ladder_market}_Line_{k}" in df_calc.columns:
            max_k = k
            break
    if max_k == 0:
        st.info("No BDL alt lines found in this CSV (BDL_*_Line_i columns missing).")
    else:
        ladd = build_ladder_alerts(
            df_calc,
            market=ladder_market,
            min_line=float(min_line),
            min_ev=float(min_ev),
            min_model_pct=float(min_model),
            top_k=int(max_k),
            start_from_baseline=bool(start_from_baseline),
        )
        if ladd.empty:
            st.write("No ladder alerts met your thresholds.")
        else:
            st.caption(f"Showing {len(ladd)} alerts (Top-K={max_k}).")

            # --- UI signals (no math changes) ---
            try:
                # Basic KPIs
                best_ev = pd.to_numeric(ladd.get("EV%", pd.Series(dtype=float)), errors="coerce").max()
                best_model = pd.to_numeric(ladd.get("Model%", pd.Series(dtype=float)), errors="coerce").max()
                uniq_players = ladd["Player"].nunique() if "Player" in ladd.columns else len(ladd)
                uniq_games = ladd["Game"].nunique() if "Game" in ladd.columns else None

                k1, k2, k3, k4 = st.columns(4)
                with k1:
                    st.markdown(f'<div class="wl-card"><h4>Alerts</h4><div class="wl-big">{len(ladd)}</div></div>', unsafe_allow_html=True)
                with k2:
                    st.markdown(f'<div class="wl-card"><h4>Players</h4><div class="wl-big">{int(uniq_players)}</div></div>', unsafe_allow_html=True)
                with k3:
                    be = "" if pd.isna(best_ev) else f"{best_ev:.1f}%"
                    st.markdown(f'<div class="wl-card"><h4>Best EV%</h4><div class="wl-big">{be}</div></div>', unsafe_allow_html=True)
                with k4:
                    bm = "" if pd.isna(best_model) else f"{best_model:.1f}%"
                    st.markdown(f'<div class="wl-card"><h4>Best Model%</h4><div class="wl-big">{bm}</div></div>', unsafe_allow_html=True)

                # Quick explain (Why + key drivers) for a selected rung
                if {"Player","Market","Line","Why"}.issubset(set(ladd.columns)):
                    st.markdown("#### 🔥 Why this is fire")
                    ladd["_pick_label"] = (
                        ladd["Player"].astype(str) + " — " +
                        ladd["Market"].astype(str) + " " +
                        ladd["Line"].astype(str) + " (" +
                        safe_str(ladd, "Book") + " " +
                        safe_str(ladd, "Odds") + ")"
                    )
                    pick = st.selectbox("Pick an alert to inspect", options=ladd["_pick_label"].tolist(), index=0, key="ladder_pick")
                    row = ladd[ladd["_pick_label"] == pick].iloc[0]

                    # --- UI-only Earned / Tail verdict (no math changes) ---
                    def _num(x):
                        try:
                            if x is None: return None
                            s = str(x).strip()
                            if s == "" or s.lower() == "none" or s.lower() == "nan": return None
                            return float(s)
                        except Exception:
                            return None

                    evv = _num(row.get("EV%"))
                    mod = _num(row.get("Model%"))
                    rung = _num(row.get("Rung"))
                    defweak = _num(row.get("Opp_DefWeak"))
                    proof = str(row.get("Proof","") or "")
                    alert = str(row.get("Alert","") or "")

                    big3 = 0
                    for k in ["OppSOG_L10","OppSOG_L50","5v5Share%","DefV"]:
                        if _num(row.get(k)) is not None:
                            big3 += 1

                    is_star = ("STAR" in proof.upper()) or ("ELITE" in proof.upper())
                    strong_def = (defweak is not None and defweak <= 25)

                    earned_ui = (("GREAT" in alert.upper()) or
                                 (evv is not None and evv >= 8 and mod is not None and mod >= 55 and is_star and (rung is None or rung <= 1.0) and (big3 >= 2)))

                    tail_ui = (not earned_ui) and (
                                (rung is not None and rung >= 2.0) or
                                (mod is not None and mod < 52 and strong_def) or
                                (evv is not None and evv >= 20 and mod is not None and mod < 55)
                              )

                    verdict = "🪜 EARNED LADDER" if earned_ui else ("⚠️ TAIL LADDER (sprinkle only)" if tail_ui else "👀 WORTH A LOOK")
                    vcls = "wl-pill-green" if earned_ui else ("wl-pill-muted" if tail_ui else "wl-pill-yellow")

                    st.markdown(
                        f"<div class='wl-card { 'wl-card-earned' if earned_ui else ('wl-card-tail' if tail_ui else '') }'>"
                        f"<span class='wl-pill {vcls}'>{verdict}</span>"
                        f"<span class='wl-pill wl-pill-blue'>Model {'' if mod is None else f'{mod:.1f}%'} </span>"
                        f"<span class='wl-pill wl-pill-green'>EV {'' if evv is None else f'{evv:.1f}%'} </span>"
                        f"<span class='wl-pill wl-pill-muted'>Rung {'' if rung is None else f'{rung:.1f}'} </span>"
                        f"</div>",
                        unsafe_allow_html=True
                    )


                    # Pills summarizing the drivers (already computed columns)
                    pills = []
                    if "DefV" in row.index and str(row.get("DefV","")).strip():
                        pills.append(("DefV " + str(row.get("DefV")), "wl-pill-red"))
                    if "SlotSA60" in row.index and str(row.get("SlotSA60","")).strip():
                        pills.append(("SlotSA60 " + str(row.get("SlotSA60")), "wl-pill-blue"))
                    if "5v5Share%" in row.index and str(row.get("5v5Share%","")).strip():
                        pills.append(("5v5 Share " + str(row.get("5v5Share%")) + "%", "wl-pill-green"))
                    if "OppSOG_L10" in row.index and str(row.get("OppSOG_L10","")).strip():
                        pills.append(("Opp SOG L10 " + str(row.get("OppSOG_L10")), "wl-pill-yellow"))
                    if "OppSOG_L50" in row.index and str(row.get("OppSOG_L50","")).strip():
                        pills.append(("Opp SOG L50 " + str(row.get("OppSOG_L50")), "wl-pill-yellow"))

                    pill_html = "".join([f'<span class="wl-pill {cls}">{escape(lab)}</span>' for lab, cls in pills]) or '<span class="wl-pill wl-neutral">No drivers found</span>'
                    st.markdown(
                        f'''
<div class="wl-card">
  <div style="margin-bottom:8px;">{pill_html}</div>
  <div style="font-size:14px;line-height:1.35;opacity:0.95;"><b>Why:</b> {escape(str(row.get("Why","")))}</div>
</div>
                        ''',
                        unsafe_allow_html=True,
                    )
                    # Cleanup helper col so it doesn't leak into the table below
                    ladd = ladd.drop(columns=["_pick_label"], errors="ignore")
            except Exception:
                pass

            cols = ["Player","Team","Game","Market","Line","Odds","Book","Model%","EV%","Rung","DefV","SlotSA60","5v5Share%","OppSOG_L10","OppSOG_L50","Why"]
            cols = [c for c in cols if c in ladd.columns]
            cfg = build_column_config(ladd, cols)
            st.dataframe(with_matchup_times(ladd, df_f)[cols], width="stretch", hide_index=True, column_config=cfg)


elif page == "📟 Calculator":
    st.subheader("📟 EV + Stake Calculator")
    st.caption("Pick a player from today’s CSV and the calculator will auto-load their line/odds/model%. Override anything if you want.")
    legend_signals()

    # Base dataset (use filtered df so user can narrow by sidebar search/team/game)
    df_calc = df_f.copy()

    # Player dropdown
    players = []
    if "Player" in df_calc.columns:
        players = sorted([p for p in df_calc["Player"].dropna().astype(str).unique().tolist() if p.strip()])

    c1, c2, c3 = st.columns([1.4, 1.0, 1.0])
    with c1:
        player_sel = st.selectbox("Player", options=["(Manual)"] + players, index=0, key="calc_player")
    with c2:
        market = st.selectbox("Market", ["Points", "SOG", "Goal", "Assists"], index=0, key="calc_market")
    with c3:
        bankroll = st.number_input("Bankroll ($)", min_value=0.0, value=1000.0, step=50.0, key="calc_bankroll")

    mcfg = _calc_market_map(market)

    # -------------------------
    # 🚨 Ladder Alerts (UI only)
    # -------------------------
    
    # -------------------------
    # Ladder Alerts (UI only)
    # -------------------------
    st.info("Ladders moved: use the **🪜 Ladder Alerts** page for full ladder scanning.")

    # Pull row for the selected player (first match)
    row = None
    if player_sel != "(Manual)" and "Player" in df_calc.columns:
        hit = df_calc[df_calc["Player"].astype(str) == str(player_sel)]
        if len(hit) > 0:
            row = hit.iloc[0]

    # Resolve auto values (mainline by default)
    auto_line = None
    auto_odds = None
    auto_p = None
    auto_ev = None
    auto_conf = None
    auto_matrix = None
    auto_green = None
    auto_ev_icon = None

    def _get_num_from_row(r, col):
        try:
            if r is None or col not in df_calc.columns:
                return None
            v = r.get(col, None)
            if v is None or (isinstance(v, float) and math.isnan(v)):
                return None
            return float(v)
        except Exception:
            return None

    # Helper: pick from Alt-line columns if present
    def _resolve_alt_cols(market_name: str, idx: int) -> tuple[float | None, float | None, float | None]:
        """Return (line, odds, p_model) for alt index idx (1..K) if present.

        Tracker schema (from odds_ev_bdl.py):
          - line/odds: BDL_{M}_Line_{i}, BDL_{M}_Odds_{i}
          - model prob: {M}_p_model_over_{i}  (or {M}_Model%_{i})
        """
        if row is None:
            return (None, None, None)

        M = str(market_name).strip()

        lc = f"BDL_{M}_Line_{idx}"
        oc = f"BDL_{M}_Odds_{idx}"
        pc = f"{M}_p_model_over_{idx}"
        mp = f"{M}_Model%_{idx}"

        l = _get_num_from_row(row, lc)
        o = _get_num_from_row(row, oc)

        p = _get_num_from_row(row, pc)
        if p is None:
            mpp = _get_num_from_row(row, mp)
            if mpp is not None:
                p = float(mpp) / 100.0

        return (l, o, p)

    if row is not None:
        auto_line = _get_num_from_row(row, mcfg["line_col"])
        auto_odds = _get_num_from_row(row, mcfg["odds_col"])
        # model prob: prefer p_model_over (0-1), else Model% (0-100)
        auto_p = _get_num_from_row(row, mcfg.get("p_model_col", ""))
        if auto_p is None:
            mp = _get_num_from_row(row, mcfg.get("modelpct_col", ""))
            if mp is not None:
                auto_p = float(mp) / 100.0
        auto_ev = _get_num_from_row(row, mcfg.get("evpct_col", ""))
        auto_conf = _get_num_from_row(row, mcfg.get("conf_col", ""))
        try:
            auto_matrix = str(row.get(mcfg.get("matrix_col",""), "")).strip()
        except Exception:
            auto_matrix = ""
        try:
            auto_green = bool(row.get(mcfg.get("green_col",""), False))
        except Exception:
            auto_green = False
        try:
            auto_ev_icon = str(row.get(mcfg.get("ev_icon_col",""), "")).strip()
        except Exception:
            auto_ev_icon = ""

    # Unique keys per (player, market) so switching doesn't "carry" stale values
    # (avoid truncation collisions by hashing)
    import hashlib
    key_prefix = "calc_" + hashlib.md5(f"{str(player_sel)}|{market}".encode()).hexdigest()

    # If alt lines exist for this market, allow selecting which line to cash-check
    alt_labels = ["Mainline"]
    if row is not None:
        M = str(market).strip()
        # show only available BDL alt lines for this market
        for i in range(1, 7):
            lc = f"BDL_{M}_Line_{i}"
            if lc in df_calc.columns:
                lv = _get_num_from_row(row, lc)
                if lv is not None:
                    alt_labels.append(f"Alt {i} ({lv:.1f})")

    if len(alt_labels) > 1:
        pick = st.selectbox("Line source", alt_labels, index=0, key=f"{key_prefix}_pick")
        if pick.startswith("Alt"):
            try:
                idx = int(pick.split()[1])
            except Exception:
                idx = None
            if idx:
                l2, o2, p2 = _resolve_alt_cols(market, idx)
                if l2 is not None:
                    auto_line = l2
                if o2 is not None:
                    auto_odds = o2
                if p2 is not None:
                    auto_p = p2

    def _parse_american_odds_text(s: str) -> float | None:
        """Parse American odds from user text. Accepts +120, -110, unicode minus."""
        try:
            if s is None:
                return None
            t = str(s).strip()
            if not t:
                return None
            t = t.replace("−", "-")
            if t.startswith("+"):
                t = t[1:]
            return float(int(t))
        except Exception:
            return None

    st.markdown("### Inputs (auto-filled when player selected)")
    i1, i2, i3, i4 = st.columns([1.0, 1.0, 1.0, 1.2])
    with i1:
        line = st.number_input("Line", value=float(auto_line) if auto_line is not None else 0.5, step=0.5, key=f"{key_prefix}_line")
    with i2:
        odds_str = st.text_input(
            "Odds (American)",
            value=str(int(auto_odds)) if auto_odds is not None else "-110",
            help="Examples: -110, +120",
            key=f"{key_prefix}_odds_str",
        )
        odds = _parse_american_odds_text(odds_str)
        if odds is None:
            st.warning("Invalid odds format. Use -110 or +120.")
            odds = float(int(auto_odds)) if auto_odds is not None else -110.0
    with i3:
        override_model = st.checkbox("Override Model%", value=False, key=f"{key_prefix}_ovp")
        if (auto_p is not None) and (not override_model):
            model_prob = float(auto_p)
            st.metric("Model win probability", f"{model_prob*100.0:.1f}%")
        else:
            model_prob = st.slider(
                "Model win probability (%)",
                1.0, 99.0,
                float(auto_p * 100.0) if auto_p is not None else 55.0,
                0.5,
                key=f"{key_prefix}_p"
            ) / 100.0
    with i4:
        use_manual_ev = st.checkbox("Override EV% manually", value=False, key=f"{key_prefix}_usem")
        manual_ev = st.number_input("Manual EV% (if overriding)", value=float(auto_ev) if auto_ev is not None else 0.0, step=0.5, key=f"{key_prefix}_mev")

    s1, s2, s3 = st.columns([1.0, 1.0, 1.0])
    with s1:
        kelly_frac = st.slider("Kelly Fraction", 0.0, 1.0, 0.25, 0.05, key=f"{key_prefix}_kf")
    with s2:
        max_pct = st.slider("Max Stake cap (% bankroll)", 0.0, 0.20, 0.05, 0.01, key=f"{key_prefix}_cap")
    with s3:
        st.caption("Tip: Best bets are **🟢 + 💰**. Calculator helps size the bet.")

    # Use shared odds math (single source of truth)
    imp, ev_pct_calc, kelly, dec = calc_ev_pct_and_kelly(float(model_prob), float(odds))


    p = float(model_prob)

    # EV% is calculated from (model_prob, odds) via calc_ev_pct_and_kelly above.
    ev_pct = float(ev_pct_calc)
    if use_manual_ev:
        ev_pct = float(manual_ev)

    fair_dec = (1.0 / p) if p > 0 else 999.0

    stake = bankroll * float(kelly) * float(kelly_frac)
    stake = min(stake, bankroll * float(max_pct))


    st.markdown("### Results")
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Decimal Odds", f"{dec:.3f}")
    r2.metric("Implied Prob", f"{imp*100:.1f}%")
    r3.metric("Model Prob", f"{p*100:.1f}%")
    r4.metric("EV%", f"{ev_pct:+.1f}%")

    r1, r2, r3 = st.columns(3)
    r1.metric("Fair Decimal", f"{fair_dec:.3f}")
    r2.metric("Edge (Model-Imp)", f"{(p-imp)*100:.1f}%")
    r3.metric("Kelly % (full)", f"{kelly*100:.2f}%")

    r1, r2 = st.columns(2)
    r1.metric("Recommended Stake ($)", f"{stake:.2f}")
    r2.metric("Stake % bankroll", f"{(stake/bankroll*100.0) if bankroll>0 else 0.0:.2f}%")

    # Signal callout
    label, emoji, why = warlord_call(ev_pct, kelly)
    if ev_pct >= 5:
        st.success(f"{emoji} **{label}** — {why}")
    elif ev_pct >= 0:
        st.warning(f"{emoji} **{label}** — {why}")
    else:
        st.error(f"{emoji} **{label}** — {why}")

    # Player context panel (when selected)
    if row is not None:
        st.markdown("### Player context (from today’s CSV)")
        c1, c2, c3, c4 = st.columns([1,1,1,1])
        c1.metric("Conf", f"{auto_conf:.0f}" if auto_conf is not None else "—")
        c2.metric("Matrix", auto_matrix if auto_matrix else "—")
        c3.metric("Earned Green", "🟢" if auto_green else "—")
        c4.metric("+EV", "💰" if str(auto_ev_icon).strip() == "💰" else "—")

        if auto_ev is not None and not use_manual_ev:
            st.caption(f"EV% from CSV: **{auto_ev:+.1f}%** (you can override if shopping a different book/price).")
        st.caption("Remember: **Calculator is sizing + price check**. Your model signals are still king.")



elif page == "🧾 Log Bet":
    st.subheader("🧾 Log Bet — append-only Warlord Ledger")
    if source == "demo":
        st.info("Bet logging is disabled for the synthetic preview tracker.")
        st.stop()
    if not owner_access:
        st.warning("Owner access is required to write the bet ledger.")
        st.stop()
    ledger_mode = _owner_setting("WARLORD_LEDGER_MODE").lower()
    ledger_database_url = _owner_setting("WARLORD_LEDGER_DATABASE_URL")
    if ledger_mode not in {"local", "postgres"} or (ledger_mode == "postgres" and not ledger_database_url):
        st.warning("Bet logging is locked until private ledger storage is configured.")
        st.stop()
    st.caption("Enter only what you actually bet. Everything else auto-fills from today’s model CSV.")
    legend_signals()

    df_log = df_f.copy()

    # Paths
    ledger_dir, betslip_path, events_path = _ledger_paths(OUTPUT_DIR)
    st.caption("Private PostgreSQL ledger" if ledger_mode == "postgres" else f"Local ledger folder: `{ledger_dir}`")

    # Player dropdown
    players = []
    if "Player" in df_log.columns:
        players = sorted([p for p in df_log["Player"].dropna().astype(str).unique().tolist() if p.strip()])

    c1, c2, c3 = st.columns([1.6, 1.0, 1.0])
    with c1:
        player_sel = st.selectbox("Player", options=players, index=0 if players else None, key="log_player")
    with c2:
        market = st.selectbox("Market", ["Points", "SOG", "Goal", "Assists"], index=0, key="log_market")
    with c3:
        book = st.text_input("Book", value="", placeholder="DK / FD / MGM / CZR...", key="log_book")

    # Find player row
    row = None
    if player_sel and "Player" in df_log.columns:
        hit = df_log[df_log["Player"].astype(str) == str(player_sel)]
        if len(hit) > 0:
            row = hit.iloc[0]

    mcfg = _calc_market_map(market)

    def _get_num_from_row(r, col):
        try:
            if r is None or col not in df_log.columns:
                return None
            v = r.get(col, None)
            if v is None or (isinstance(v, float) and math.isnan(v)):
                return None
            return float(v)
        except Exception:
            return None

    # Auto values
    auto_date = str(row.get("Date", "")) if row is not None and "Date" in df_log.columns else ""
    auto_game = str(row.get("Game", "")) if row is not None and "Game" in df_log.columns else ""
    auto_opp = str(row.get("Opp", "")) if row is not None and "Opp" in df_log.columns else ""
    auto_goalie = str(row.get("Opp_Goalie", "")) if row is not None and "Opp_Goalie" in df_log.columns else ""

    auto_line = _get_num_from_row(row, mcfg.get("line_col", "")) if row is not None else None
    auto_odds = _get_num_from_row(row, mcfg.get("odds_col", "")) if row is not None else None

    # model prob: prefer p_model_over (0-1), else Model% (0-100)
    auto_p = _get_num_from_row(row, mcfg.get("p_model_col", "")) if row is not None else None
    if auto_p is None and row is not None:
        mp = _get_num_from_row(row, mcfg.get("modelpct_col", ""))
        if mp is not None:
            auto_p = float(mp) / 100.0

    auto_conf = _get_num_from_row(row, mcfg.get("conf_col", "")) if row is not None else None
    auto_matrix = str(row.get(mcfg.get("matrix_col", ""), "")).strip() if row is not None else ""
    auto_green = bool(row.get(mcfg.get("green_col", ""), False)) if row is not None else False
    auto_ev_icon = str(row.get(mcfg.get("ev_icon_col", ""), "")).strip() if row is not None else ""

    # Extra model context
    auto_tier = str(row.get("Talent_Tier", "")) if row is not None and "Talent_Tier" in df_log.columns else ""
    proof_col = mcfg.get("proof_col", "")
    why_col = mcfg.get("why_col", "")
    auto_proof = int(row.get(proof_col, 0)) if row is not None and proof_col and proof_col in df_log.columns else 0
    auto_why = str(row.get(why_col, "")) if row is not None and why_col and why_col in df_log.columns else ""

    # Inputs you control
    kpref = f"log_{player_sel}_{market}".replace(" ", "_")[:90]
    i1, i2, i3, i4 = st.columns([1.0, 1.0, 1.0, 1.0])
    with i1:
        line = st.number_input("Line", value=float(auto_line) if auto_line is not None else 0.5, step=0.5, key=f"{kpref}_line")
    with i2:
        odds_taken = st.number_input("Odds taken (American)", value=int(auto_odds) if auto_odds is not None else -110, step=5, key=f"{kpref}_odds")
    with i3:
        override_model = st.checkbox("Override Model%", value=False, key=f"{kpref}_ovp")
        if (auto_p is not None) and (not override_model):
            model_prob = float(auto_p)
            st.metric("Model win probability", f"{model_prob*100.0:.1f}%")
        else:
            model_prob = st.slider(
                "Model win probability (%)",
                1.0, 99.0,
                float(auto_p * 100.0) if auto_p is not None else 55.0,
                0.5,
                key=f"{kpref}_p"
            ) / 100.0
    with i4:
        stake_u = st.number_input("Stake (u)", min_value=0.0, max_value=float(MAX_STAKE_U), value=1.0, step=0.25, key=f"{kpref}_u")

    notes = st.text_input("Notes (optional)", value="", key=f"{kpref}_notes")

    # Derived
    imp, ev_pct, kelly, dec = calc_ev_pct_and_kelly(model_prob, odds_taken)
    ev_flag = bool(ev_pct >= 5.0)
    lock_flag = bool(auto_green and ev_flag)

    st.markdown("### Snapshot")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Earned Green", "🟢" if auto_green else "—")
    s2.metric("+EV", "💰" if ev_flag else "—")
    s3.metric("LOCK", "🔒" if lock_flag else "—")
    s4.metric("Stake", f"{stake_u:.2f}u  (${'{:.0f}'.format(stake_u*UNIT_VALUE_USD)})")

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Implied %", f"{imp*100:.1f}%")
    s2.metric("Model %", f"{model_prob*100:.1f}%")
    s3.metric("EV% (recalc)", f"{ev_pct:+.1f}%")
    s4.metric("Kelly (full)", f"{kelly*100:.2f}%")

    if row is not None:
        st.caption(f"Model context: Conf={auto_conf:.0f} | Matrix={auto_matrix or '—'} | Tier={auto_tier or '—'} | Proofs={auto_proof} | Why={auto_why or '—'}")
        if auto_ev_icon == '💰':
            st.caption("Note: CSV already flagged this as 💰 at its listed odds — ledger uses the odds you took.")

    # Log button
    if st.button("🧾 Log Bet (append)", width="stretch"):
        dt_now = datetime.now(timezone.utc).isoformat()
        date_str = auto_date or datetime.now().strftime('%Y-%m-%d')
        bet_id = make_bet_id(date_str, player_sel, market, line, odds_taken)

        row_out = {
            'bet_id': bet_id,
            'date': date_str,
            'datetime_placed': dt_now,
            'game': auto_game,
            'player': str(player_sel),
            'market': market.upper(),
            'line': float(line),
            'odds_taken': int(odds_taken),
            'book': book.strip() if book.strip() else '',
            'stake_u': float(stake_u),
            'earned_green': int(bool(auto_green)),
            'ev_flag': int(bool(ev_flag)),
            'lock_flag': int(bool(lock_flag)),
            'conf': float(auto_conf) if auto_conf is not None else '',
            'matrix': auto_matrix,
            'model_pct': round(model_prob*100.0, 2),
            'imp_pct': round(imp*100.0, 2),
            'ev_pct': round(ev_pct, 2),
            'tier': auto_tier,
            'proof_count': int(auto_proof),
            'why_tags': auto_why,
            'opp': auto_opp,
            'opp_goalie': auto_goalie,
            'notes': notes,
        }

        try:
            if ledger_mode == "postgres":
                _append_cloud_bet(ledger_database_url, row_out)
            else:
                _append_csv_row(betslip_path, row_out, BETSLIP_HEADERS)
        except Exception:
            st.error("Bet was not saved. Check the private ledger connection before trying again.")
        else:
            st.success(f"Logged: **{bet_id}** → {stake_u:.2f}u")

    # Show recent bets
    try:
        if ledger_mode == "postgres":
            recent = _recent_cloud_bets(ledger_database_url, 10)
            if recent:
                st.markdown("### Recent logs")
                st.dataframe(pd.DataFrame(recent), width="stretch", hide_index=True)
            else:
                st.info("No bets logged yet.")
        elif os.path.exists(betslip_path):
            st.markdown("### Recent logs")
            tail = pd.read_csv(betslip_path).tail(10)
            st.dataframe(tail, width="stretch", hide_index=True)
        else:
            st.info("No betslip.csv yet — first log will create it.")
    except Exception:
        st.warning("Could not read the private ledger right now.")

elif page == "📊 Results":
    st.subheader("📊 Graded slates")
    st.caption("Every saved model row is matched to final NHL game records. W/L/P applies only when that market had a line. Missing players, unfinished games, and missing lines stay ungraded. PPP uses officially credited goals and assists on power-play goals. Named PP moves use their saved exact-0.5 quotes and versioned rules.")
    graded_dir = Path(OUTPUT_DIR) / "graded"
    for grade_name, grade_sha in _published_grade_manifest():
        grade_path = graded_dir / grade_name
        if local_matches_sha(grade_path, grade_sha):
            continue
        grade_content = _published_grade_bytes(grade_name, grade_sha)
        if grade_content:
            try:
                save_if_changed(grade_path, grade_content)
            except OSError:
                pass
    move_files = sorted(graded_dir.glob("moves_*.csv"))
    graded_files_for_prices = sorted(graded_dir.glob("tracker_*_GRADED.csv"))
    if graded_files_for_prices:
        from price_validation import price_records, summarize_prices
        priced_frames = []
        research_frames = []
        for price_file in graded_files_for_prices:
            try:
                graded_frame = pd.read_csv(price_file, low_memory=False)
                priced_frames.append(price_records(graded_frame))
                research_frames.append(graded_frame)
            except (OSError, ValueError, pd.errors.ParserError) as error:
                st.warning(f"Could not read {price_file.name} for the price audit: {error}")
        if research_frames:
            research_grades = pd.concat(research_frames, ignore_index=True)
            if "Forge_Version" in research_grades:
                from forge_live import returns as forge_forward_returns
                st.subheader("⚒ Forge · forward results")
                st.caption("Only finalized frozen matches from Dec 19 onward. One unit per recorded price. Overlapping moves are reported separately.")
                _forge_results = forge_forward_returns(research_grades)
                if _forge_results:
                    st.dataframe(pd.DataFrame(_forge_results), hide_index=True, width="stretch")
                else:
                    st.caption("Waiting for settled Forge matches.")
            from forge_board import trial_results
            st.subheader("⚒ Forge · new profiles")
            st.caption("Since Dec 26, 2026 · frozen pregame prices · final grades only. Watch and parked profiles are tracked separately. Overlapping records cannot be added.")
            st.dataframe(pd.DataFrame(trial_results(research_grades)), hide_index=True, width="stretch")
            from pp_tracking import tracking_summary as _pp_tracking_summary
            from grade_daily_tracker import move_results as _frozen_move_results
            pp_tracking = _pp_tracking_summary(research_grades, _frozen_move_results(research_grades))
            with st.expander("Power Play · named move results and units", expanded=True):
                st.caption("Each move is reported separately at one unit per settled saved price. Moves share players; their units cannot be added into one portfolio. Reconstructed rows use archived pregame inputs and remain separate from moves captured before puck drop. These are model records, separate from your personal bets.")
                pp_rows=[]
                for record in pp_tracking['moves']:
                    settled=record['Wins']+record['Losses']
                    pp_rows.append({'Move':record['Move'],
                        'Tracking':'Reconstructed pregame inputs' if record['Tracking_Mode']=='RECONSTRUCTED_ASOF' else 'Pregame capture',
                        'Hits / plays':f"{record['Wins']}/{settled}", 'Hit %':record['Hit_Pct'],
                        'Avg posted BE %':record['Average_Book_BE'], 'Gap (pp)':record['Gap_pp'],
                        'Unique players':record['Unique_Players'], 'Profit (1u/pick)':record['Profit_Units'],
                        'ROI %':record['ROI_Pct'], 'Unresolved':record['Unresolved'],
                        'Kit':record['Kit_Version'], 'Record version':record['Record_Version']})
                if pp_rows:
                    st.dataframe(pd.DataFrame(pp_rows),width="stretch",hide_index=True)
                else:
                    st.info("No frozen PP move captures yet. Future slate runs will preserve all 20 approved definitions; unrecorded past moves are not guessed.")
            with st.expander("Points 1.5 · research signals versus book price", expanded=True):
                st.caption("Green 1.5-point plays only. PP pressure and 5v5 shot-generator tags overlap; their records cannot be added together. Each price is the saved pregame price. These are observed results, not tonight's hit probabilities or named moves.")
                discovery = _summarize_points15_research(research_grades, forward=False)
                if not discovery.empty:
                    st.markdown("**Current-season discovery sample · through Oct 27**")
                    st.dataframe(discovery, width="stretch", hide_index=True)
                forward_results = _summarize_points15_research(research_grades, forward=True)
                st.markdown("**Forward tracking · Oct 28 onward**")
                if forward_results.empty:
                    st.caption("No settled Green 1.5-point prices with these research fields yet.")
                else:
                    st.dataframe(forward_results, width="stretch", hide_index=True)
        if priced_frames:
            priced = pd.concat(priced_frames, ignore_index=True)
            with st.expander("Forward move results versus captured book prices", expanded=True):
                st.caption("Each row uses the pregame book price. Profit assumes one unit on every settled pick. The Tracking column separates original pregame captures from explicit archived-input reconstructions. A move's old hit rate is separate from these new-season price results. Overlapping moves share outcomes; returns are not a combined betting portfolio.")
                price_summary = summarize_prices(priced)
                if price_summary.empty:
                    st.info("No named moves with settled captured prices yet. New graded slates will fill this table.")
                else:
                    st.dataframe(price_summary, width="stretch", hide_index=True)
                    st.caption("Early samples and positive returns do not establish an edge. Compare the same move and price band across later dates before changing thresholds.")
                    with st.expander("See every captured move and price"):
                        st.dataframe(priced.sort_values(["Date", "Market", "Player"], ascending=[False, True, True]),
                                     width="stretch", hide_index=True)
    if move_files:
        with st.expander("Forward results by named move", expanded=True):
            move_frames = []
            for move_file in move_files:
                try:
                    move_frames.append(pd.read_csv(move_file, low_memory=False))
                except (OSError, ValueError, pd.errors.ParserError) as error:
                    st.warning(f"Could not read {move_file.name}: {error}")
            if move_frames:
                all_moves = pd.concat(move_frames, ignore_index=True)
                if not all_moves.empty:
                    st.caption("Original pregame captures and explicit reconstructions are grouped separately. Moves overlap on players, so their totals cannot be added together.")
                    for field,default in [('Tracking_Mode','PREGAME_CAPTURED'),('Record_Version','')]:
                        if field not in all_moves:all_moves[field]=default
                        all_moves[field]=all_moves[field].fillna(default)
                    min_picks = st.number_input("Minimum settled picks", min_value=0, max_value=10000, value=1, step=1)
                    board_rows = []
                    for (version, market, move, kind, rule, tracking, record_version), subset in all_moves.groupby(
                        ["Kit_Version", "Market", "Move", "Kind", "Rule", "Tracking_Mode", "Record_Version"], dropna=False, sort=True
                    ):
                        wins = int(subset["Outcome"].eq("W").sum())
                        losses = int(subset["Outcome"].eq("L").sum())
                        pushes = int(subset["Outcome"].eq("P").sum())
                        settled = wins + losses
                        if settled < min_picks:
                            continue
                        board_rows.append({"Market": market, "Move": move, "Class": kind,
                                           "Wins": wins, "Losses": losses, "Pushes": pushes,
                                           "Picks": settled, "Hit %": round(100 * wins / settled, 1) if settled else None,
                                           "Players": int(subset["Player"].nunique()),
                                           "Dates": int(subset["Date"].nunique()),
                                           "Unresolved": int(len(subset) - settled - pushes),
                                           "Tracking": "Reconstructed pregame inputs" if tracking == "RECONSTRUCTED_ASOF" else "Pregame capture",
                                           "Record version": record_version,
                                           "Rule": rule, "Kit": version})
                    if board_rows:
                        move_board = pd.DataFrame(board_rows).sort_values(["Picks", "Hit %"], ascending=False)
                        st.dataframe(move_board, width="stretch", hide_index=True)
                    else:
                        st.info("No named move has a settled pick at this volume yet.")
                else:
                    st.info("Move tags are saved; no named move fired on the graded slates yet.")
    else:
        st.caption("Forward named-move tracking starts with the first slate saved with a move kit version.")
    summaries = sorted(graded_dir.glob("tracker_*_summary.json"), reverse=True)
    if not summaries:
        st.info("No graded slate yet. The morning grading job will add the first one after a saved slate finishes.")
    else:
        selected_summary = st.selectbox("Slate", summaries, format_func=lambda path: path.name.removeprefix("tracker_").removesuffix("_summary.json"))
        try:
            summary = json.loads(selected_summary.read_text(encoding="utf-8"))
            graded_path = selected_summary.with_name(selected_summary.name.replace("_summary.json", "_GRADED.csv"))
            graded = pd.read_csv(graded_path, low_memory=False)
        except (OSError, ValueError, pd.errors.ParserError) as error:
            st.error(f"Could not load the graded slate: {error}")
        else:
            status_counts = summary.get("grade_status", {})
            m1, m2, m3 = st.columns(3)
            m1.metric("Tracker rows", len(graded))
            m2.metric("Players with final stats", status_counts.get("FINAL", 0))
            m3.metric("Unresolved rows", len(graded) - status_counts.get("FINAL", 0))
            unresolved = [{"Reason": reason, "Rows": count} for reason, count in status_counts.items() if reason != "FINAL"]
            if unresolved:
                st.dataframe(pd.DataFrame(unresolved), width="stretch", hide_index=True)
            st.caption("Goals and ATG are separate line columns for the same scoring stat; a player may appear in both. Do not add their sample counts together.")
            market_results = summary.get("markets", {})
            market_rows = []
            for market in ("Points", "Assists", "SOG", "Goal", "ATG", "PPP"):
                if market not in market_results:
                    continue
                counts = market_results.get(market, {})
                wins, losses, pushes = (int(counts.get(key, 0)) for key in ("W", "L", "P"))
                settled = wins + losses
                market_rows.append({
                    "Market": market, "Wins": wins, "Losses": losses, "Pushes": pushes,
                    "Hit %": round(100 * wins / settled, 1) if settled else None,
                    "Rows without a settled line": int(counts.get("UNSET", 0)),
                })
            st.dataframe(pd.DataFrame(market_rows), width="stretch", hide_index=True)
            st.caption(f"Source: {summary.get('source_file', 'dated tracker')} · Grader: {summary.get('grader_version', 'unknown')}")
            status_filter = st.selectbox("Show rows", ["All", "Final stats", "Unresolved"])
            if status_filter == "Final stats":
                graded = graded[graded["Grade_Status"] == "FINAL"]
            elif status_filter == "Unresolved":
                graded = graded[graded["Grade_Status"] != "FINAL"]
            result_columns = [column for column in (
                "Date", "Game", "Player", "Team", "Grade_Status", "Player_Match_Method",
                "Actual_Points", "Actual_Assists", "Actual_Goal", "Actual_SOG", "Actual_PPP",
                "Points_Line", "Outcome_Points", "Assists_Line", "Outcome_Assists",
                "SOG_Line", "Outcome_SOG", "Goal_Line", "Outcome_Goal", "ATG_Line", "Outcome_ATG",
                "BDL_PPP_Line", "BDL_PPP_Odds", "BDL_PPP_Book", "Outcome_PPP",
            ) if column in graded.columns]
            st.dataframe(with_matchup_times(graded)[result_columns], width="stretch", hide_index=True)

elif page == "Guide":
    st.subheader("📘 Guide — How to use")
    st.markdown(r"""
## The 60-second workflow
1) **Start on Board**
   - Sorted best-first (**Best_Conf → Goalie_Weak → Opp_DefWeak**)
   - Look for **Tier_Tag + HOT regression + weak matchup** stacking

2) **Open a market view** (Points / SOG / Goal / Assists)
   - Use **Min Conf** slider to tighten
   - Use **Colors** to hide red
   - Use **Only 🔥** to isolate your shortlist

3) **Read the move and its sample**
   - Start with the market's **Green** and line (0.5, 1.5, 2.5, or 3.5).
   - Check the named move's exact conditions, graded wins/picks, and later sample.
   - **TRACK** means the subset is smaller or exploratory; watch it on new slates.

Historical hit rates describe the saved model picks. Several moves can fire on the same player, and their samples overlap.

---

## EV / Odds columns — what they mean
**Line** → What must happen to win (threshold)  
**Odds** → Payout price (American odds)  
**Model%** → Our model probability the Over hits  
**Imp%** → Sportsbook implied probability from odds  
**EV%** → Expected value edge (positive = good)  
**💰** → Approved +EV wager (EV% cleared our threshold)

### Line vs Odds (common confusion)
- `Points_Line = 3.0` means **Over 3.0 → 4+ points**
- `Points_Odds_Over = +900` means **risk 1 to win 9**
So “300/900” is **odds**, not the line.

### Milestone mapping (how Overs work)
- 0.5 → **1+**
- 1.0 → **2+ to win** (exactly 1 pushes)
- 1.5 → **2+**
- 2.0 → **3+ to win** (exactly 2 pushes)
- 2.5 → **3+**
- 3.0 → **4+**
(Over X.0 = X+1)

### EV% interpretation
- **< 0%** → bad price (-EV)
- **0–4%** → thin edge
- **5–9%** → decent edge
- **10%+** → strong edge (this is where 💰 triggers)

### Why EV fields can be blank
Usually means:
- no odds posted for that player/market yet
- market not offered for that player
- early slate (books post props in waves)

---

## Your key signals
### Matrix_* (Green/Yellow/Red)
- **Green** = baseline conditions met
- **Yellow** = borderline
- **Red** = failed

### Conf_* (0–100)
Confidence after gates/adjustments.

### Earned Green 🟢
This is your strict “playable” rule.

---

## Earned Green rules (plain English)
### 🟢 SOG
Matrix green + confidence gate + volume/intent confirmation.

### 🟢 Points
Matrix green + confidence gate + involvement proofs pass.

### 🟢 Goal
Matrix green + confidence gate + due/env/drought proof hits.

### 🟢 Assists
Matrix green + Conf_Assists ≥ 80 + the current 0.5 line gate. Named Assists moves have their own thresholds.

---

## Daily move review
- Check the slate date before using the board.
- Start with Green and the actual market line, then read the active move rules.
- Compare volume and later-period results. Treat small TRACK subsets as candidates to monitor.
- Use odds as the available price, not as a condition for the named move.

---

## Troubleshooting
If a market page looks blank:
- Min Conf too high
- Color filters hiding everything
- Odds not posted yet
""")

elif page == "Ledger":
    st.subheader("📜 Ledger — Class rules and signals")
    _ledger_frame, _ledger_date = _class_slate_frame(df_f)
    st.caption(f"Class counts use the latest date in the filtered tracker: {_ledger_date}. Move tags overlap; historical records are not slate results.")
    _ledger_boards = rank_warlords(_ledger_frame)
    for _mk in ("GOALS", "ASSISTS", "POINTS", "SOG"):
        _spec = _CLASS_RULES[_mk]
        _cards = _ledger_boards[_spec["role"]]
        with st.expander(f'{_spec["role"]} · {_mk} — {len(_cards)} priced players with moves', expanded=False):
            st.write(f'**Entry:** {_spec["entry"]}')
            st.write(_spec["note"])
            st.caption(f'{sum(card["move_count"] for card in _cards)} active player move tags shown for {_ledger_date}. These overlap and are not separate bets.')
            _move_rows = []
            for _card in _cards:
                for _move in _card["moves"]:
                    _w, _n = int(_move["wins"]), int(_move["picks"])
                    _lw, _ln = int(_move["later_wins"]), int(_move["later_picks"])
                    _move_rows.append({
                        "Player": _card["player"], "Move": _move["name"],
                        "Type": _move["kind"], "Condition": _move.get("rule", _move.get("condition", "")),
                        "Overall": f'{_w}/{_n} ({100 * _w / _n:.1f}%)' if _n else "—",
                        "Later": f'{_lw}/{_ln} ({100 * _lw / _ln:.1f}%)' if _ln else "—",
                        "Status": "TRACK" if _move.get("track") else "LAB" if _move.get("experimental") else "",
                    })
            if _move_rows:
                st.dataframe(pd.DataFrame(_move_rows), hide_index=True, width="stretch")
            else:
                st.caption("No class moves fired on priced lines in this view.")

    st.markdown("""
### Core ideas
- **Matrix_*:** quick “signal” (Green/Yellow/Red) based on the model’s conditions.
- **Conf_*:** 0–100 confidence score *after* adjustments (injury, drought bump, etc.).
- **Green_*:** “earned green” rules (your stricter gating) — not just raw confidence.

---
### Badges / Tags
- **🔥** = flagged play tag (your manual/auto “this is a real look” indicator).
- **👑 ELITE / ⭐ STAR** = talent tier tags.
- **⛔ GF GATE** = team scoring environment failed (team’s recent scoring too low).  
  When this triggers, **Goal/Points/Assists confidence is forced to 0** and Matrix becomes **FAIL_GF**.

---
### Colors (how to read them)
- **Matrix colors**
  - **Green** = conditions met
  - **Yellow** = borderline / mixed
  - **Red** = conditions failed
  - **FAIL_GF** = hard fail due to team scoring gate

- **Confidence colors**
  - **Green** = high confidence (your thresholding)
  - **Yellow** = mid
  - **Blue** = lower but usable
  - **Red** = avoid

- **Regression heat**
  - **HOT** = due/overdue (bump potential)
  - **WARM** = mild
  - **COOL** = not due

---
### Key columns (most important)
- **Best_Market / Best_Conf** = which market looks best *for that player*.
- **Reg_Gap_* / Exp_*:** expected vs actual gap (how “due” they are).
- **Goalie_Weak / Opp_DefWeak** = matchup-based vulnerability.
- **ShotIntent / ShotIntent_Pct** = volume + intent proxy for SOG.
- **Assist_ProofCount / Assist_Why** = why assists earned green was triggered.

---
### Injury logic
- **Injury_Status / Injury_Badge / Injury_DFO_Score**
  - GTD knocks confidence down
  - ROLE+ boosts slightly (if you coded it)
  - OUT/IR should be filtered via **Available**
""")

    st.info("Named moves and their exact conditions appear in each player's Full fired move list on Warlords of the Night.")



# =========================
# RAW
# =========================
else:
    st.subheader("Raw CSV (all columns)")
    st.dataframe(with_matchup_times(df_f), width="stretch", height=620, hide_index=True)


