"""Board display patch: current combined move record must round to 50% or higher.

This only selects visible cards. Frozen rules, captures, returns and saved picks
remain unchanged. Exact matching return identities prevent old-season fallback.
"""
from decimal import Decimal, InvalidOperation

VERSION = 'board-display-v18-2026-12-17-stonewall-review'
MIN_HIT_RATE_PCT = Decimal('49.5')
INSPECT_ONLY = {
    ('Assists', 'assist-2026-27-moves-v3-2026-11-24', 'assist-v3-g-p1-1-p5-3'),
    ('Assists', 'assist-2026-27-moves-v3-2026-11-24', 'assist-v3-g-p1-1-p1-1'),
    ('Assists', 'assist-2026-27-moves-v3-2026-11-24', 'assist-v3-a1-p4-2'),
    ('Assists', 'assist-2026-27-additive-2026-11-03-v1', 'assist-nov03-oracle-s-guidance'),
    ('Assists', 'assist-2026-27-moves-v3-2026-11-24', 'assist-v3-b1'),
    ('Assists', 'assist-2026-27-additions-v2-2026-11-15', 'assist-v2-f3'),
    ('Assists', 'assist-2026-27-pp-crits-v1', 'Staff (Green Stance)'),
    ('Assists', 'assist-2026-27-additions-v2-2026-11-15', 'assist-v2-f2'),
    ('Assists', 'assist-2026-27-additive-2026-11-03-v1', 'assist-nov03-staff-of-insight'),
    ('Assists', 'assist-2026-27-additions-v2-2026-11-15', 'assist-v2-f1'),
    ('Assists', 'assist-2026-27-moves-v3-2026-11-24', 'assist-v3-g'),
    ('Points', 'points-2026-27-current-2026-11-05-v1', 'final_90-01'),
    ('Points', 'points05-v6-2026-11-18', 'hit1'),
}
DEC16_INSPECT_ONLY = {
    ('Points', 'points05-v6-2026-11-18', 'vol3'),
    ('Points', 'points-2026-27-current-2026-11-05-v1', 'pprole_NHL_Opp_Goals_per_shot_allowed_pct'),
    ('Assists', 'assist-2026-27-moves-v3-2026-11-24', 'assist-v3-b12'),
    ('SOG', '2026-11-19-sog25-keepers-v3', 'Deadeye Cadence · Penalty Snare'),
    ('Points', 'points15-2026-27-additions-v2-2026-11-14', 'points15-v2-tide'),
}
POINTS_V1 = 'points-2026-27-current-2026-11-05-v1|'
POINTS_V6 = 'points05-v6-2026-11-18|'
ASSISTS_V3 = 'assist-2026-27-moves-v3-2026-11-24|'
POINTS15_SCOUT_PAUSES = {
    ('Points', 'points15-2026-27-additions-v2-2026-11-14', 'points15-v2-thunder'),
    ('Points', 'points15-2026-27-backbone-buffs-v4-2026-11-18', 'points15_a0_stonewall_ii'),
}

# Ranked fallback -> (reviewed former lead, approved replacement or Scout).
REVIEWED_FALLBACKS = {
    POINTS_V1 + 'multi28': (POINTS_V1 + 'combo_PP scoring', None),
    POINTS_V6 + 'profile_02': (POINTS_V1 + 'pprole_NHL_Opp_Goals_per_shot_allowed_pct', None),
    'SOG|Bloodtrail Strike': ('SOG|Deadeye Cadence · Penalty Snare', None),
    ASSISTS_V3 + 'assist-v3-b2': (ASSISTS_V3 + 'assist-v3-b12', ASSISTS_V3 + 'assist-v3-e1-p4-2'),
}
SCOUT_REVIEW_REASON = 'Reviewed move held in Scout'


def points15_scout_pause(move):
    identity = (move.get('market'), move.get('kit_version'), move.get('move_id') or move.get('id'))
    return identity in POINTS15_SCOUT_PAUSES


def current_record(move):
    if not isinstance(move, dict):
        return None
    # Legacy Points has a verified current-season replay. Never use its separate
    # 2025-26 seed as the headline or to bypass the current-season floor.
    from points_return_monitor import record_for as points_record
    row = points_record(move)
    if row:
        return row
    from move_return_grades import return_record
    return return_record(move)


def current_stats(move):
    row = current_record(move)
    return row.get('full') if row else None


def meets_floor(stats):
    if not isinstance(stats, dict):
        return False
    try:
        hits, plays = (Decimal(str(stats.get(k))) for k in ('hits', 'plays'))
        if not all(v.is_finite() and v == v.to_integral_value() for v in (hits, plays)):
            return False
        return plays > 0 and 0 <= hits <= plays and hits * 100 >= plays * MIN_HIT_RATE_PCT
    except (InvalidOperation, TypeError, ValueError):
        return False


def pause_reason(move):
    """Approved display pause only; matching rules and capture remain active."""
    if not isinstance(move, dict):
        return ''
    market = move.get('market')
    kit = move.get('kit_version')
    move_id = move.get('move_id') or move.get('id')
    if not move_id and market == 'Assists' and kit == 'assist-2026-27-pp-crits-v1':
        move_id = move.get('name')
    identity = (market, kit, move_id)
    if identity in INSPECT_ONLY:
        return 'Paused Dec 14 after the recent-return review. Matching plays and returns are still tracked.'
    if identity in DEC16_INSPECT_ONLY or (market, kit, move.get('name')) in DEC16_INSPECT_ONLY:
        return 'Paused Dec 16 after the condition review. Matching plays and returns are still tracked.'
    if identity in POINTS15_SCOUT_PAUSES:
        return 'Paused Dec 17 after the condition review. Matching plays and returns are still tracked.'
    if identity == ('Points', POINTS_V1.rstrip('|'), 'combo_PP scoring'):
        return 'Research only after the Dec 16 condition review. Matching plays and returns are still tracked.'
    ident = move.get('id') or str(move.get('key', '')).removeprefix('PPP|')
    if ident == 'goal_v2:F' and move.get('kit_version') == 'goal-2026-27-moves-v2-2026-11-11':
        return 'Paused Dec 12 after the Reaper’s Return shooting-percentage review. History and research tracking remain active.'
    if (ident, move.get('kit_version')) in {
        ('goal_v3:BLOOD', 'goal-2026-27-moves-v3-2026-11-23'),
        ('goal_v2:F_pp', 'goal-2026-27-moves-v2-2026-11-11'),
        ('goal_v2:G_oppsa', 'goal-2026-27-moves-v2-2026-11-11'),
    }:
        return 'Paused Dec 12 after the Goals lead review. History and research tracking remain active.'
    if ident == 'goal_v3:S_rebound' and move.get('kit_version') == 'goal-2026-27-moves-v3-2026-11-23':
        return 'Paused Dec 7 after the goal-drought review. History and research tracking remain active.'
    if ident == 'pp-stormbreakers-wrath-v1' and move.get('kit_version') == 'pp-card-kit-2026-11-07-v2':
        return 'Paused Dec 3 after the Stormbreaker fresh-results review. History and research tracking remain active.'
    if ident == 'pp-v3-ownpk96' and move.get('kit_version') == 'pp-moves-v3-2026-11-21':
        return 'Paused Dec 3 after the fresh-results review. History and research tracking remain active.'
    return ''


def board_eligible(move):
    if not isinstance(move, dict):
        return False
    if pause_reason(move):
        return False
    if any(move.get(k) for k in ('goal_retired', 'goal_archived', 'sog_retired', 'suppress_badge')):
        return False
    return meets_floor(current_stats(move))


def reviewed_fallback(best, matches, rank):
    """Apply an approved display choice to an exact former lead and fallback pair."""
    if not best or best.get('market') not in {'Points','Assists','SOG'}:
        return False, None
    record = current_record(best)
    if not record or record['key'] not in REVIEWED_FALLBACKS:
        return False, None
    former_key, approved_key = REVIEWED_FALLBACKS[record['key']]
    candidates = {}
    for move in matches:
        match = current_record(move)
        if match and match['key'] in (former_key, approved_key):
            candidates[match['key']] = move
    former = candidates.get(former_key)
    if not former or not meets_floor(current_stats(former)) or rank(former) < rank(best):
        return False, None
    promoted = candidates.get(approved_key)
    return True, promoted if board_eligible(promoted) else None

