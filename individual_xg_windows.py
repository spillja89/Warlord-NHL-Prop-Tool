"""Capture individual all-strength xG windows; never evaluate a betting rule."""
from datetime import date
import json
import math

import pandas as pd

VERSION = 'individual-xg-windows-2026-12-01-v1'
SOURCE = 'MoneyPuck individual all-strength I_F_xGoals; regular season'
FIELDS = tuple(
    f'Pregame_xG_L{window}_{suffix}'
    for window in (10, 20)
    for suffix in ('per_game', 'Games', 'ValidGames', 'Status', 'NHL_Log_Check')
) + (
    'Pregame_xG_Window_Log', 'Pregame_xG_Source',
    'Pregame_xG_Source_SHA256', 'Pregame_xG_Fetched_UTC',
    'Pregame_xG_SourceDate', 'Pregame_xG_AsOf',
    'Pregame_xG_Season', 'Pregame_xG_Capture_Version',
)


def _identity(value):
    try:
        number = float(value)
        return int(number) if math.isfinite(number) and number > 0 and number.is_integer() else None
    except (TypeError, ValueError, OverflowError):
        return None


def empty_capture(slate_date, season_start, status='Source unavailable'):
    """Missing never means zero or a shorter substitute window."""
    before = date.fromisoformat(str(slate_date)[:10]).isoformat()
    out = {
        'Pregame_xG_Window_Log': '', 'Pregame_xG_Source': SOURCE,
        'Pregame_xG_Source_SHA256': '', 'Pregame_xG_Fetched_UTC': '',
        'Pregame_xG_SourceDate': '', 'Pregame_xG_AsOf': before,
        'Pregame_xG_Season': f'{int(season_start)}-{int(season_start)+1}',
        'Pregame_xG_Capture_Version': VERSION,
    }
    for window in (10, 20):
        out.update({f'Pregame_xG_L{window}_per_game': None,
                    f'Pregame_xG_L{window}_Games': 0,
                    f'Pregame_xG_L{window}_ValidGames': 0,
                    f'Pregame_xG_L{window}_Status': status,
                    f'Pregame_xG_L{window}_NHL_Log_Check': 'Not verified'})
    return out


def from_game_frame(frame, slate_date, season_start, *, source_sha256, fetched_utc):
    """Exact last 10/20 prior appearances, including genuine zero-xG games.

    Retain the last20 game identities and values in the tracker. Invalid xG is
    kept as unknown in its actual window, never dropped to pull an older game.
    These extra fields do not replace the existing L5 inputs or model formulas.
    """
    base = empty_capture(slate_date, season_start)
    before = base['Pregame_xG_AsOf']
    required = {'playerId', 'gameId', 'gameDate', 'situation', 'I_F_xGoals', 'icetime'}
    if not required.issubset(frame):
        return {}
    grouped = {}
    invalid = set()
    columns = ['playerId', 'gameId', 'gameDate', 'I_F_xGoals', 'icetime']
    for raw_pid, raw_gid, raw_day, raw_xg, raw_toi in frame.loc[frame.situation.eq('all'), columns].itertuples(index=False, name=None):
        pid, gid, day_number = _identity(raw_pid), _identity(raw_gid), _identity(raw_day)
        if pid is None:
            continue
        # Other seasons and postseason games never belong to these windows.
        if gid is not None and not str(gid).startswith(f'{int(season_start)}02'):
            continue
        try:
            day_text = str(day_number)
            played = date.fromisoformat(f'{day_text[:4]}-{day_text[4:6]}-{day_text[6:]}').isoformat()
        except ValueError:
            invalid.add(pid)
            continue
        if played >= before:
            continue
        if gid is None or not date(int(season_start), 7, 1).isoformat() <= played:
            invalid.add(pid)
            continue
        try:
            xg, toi = float(raw_xg), float(raw_toi)
            if not math.isfinite(xg) or xg < 0 or not math.isfinite(toi) or toi <= 0:
                xg = None
        except (TypeError, ValueError, OverflowError):
            xg = None
        games = grouped.setdefault(pid, {})
        if gid in games or any(g['d'] == played for g in games.values()):
            invalid.add(pid)
        games[gid] = {'d': played, 'id': str(gid), 'xg': xg}
    result = {}
    for pid in set(grouped) | invalid:
        games = sorted(grouped.get(pid, {}).values(), key=lambda g: (g['d'], g['id']), reverse=True)
        out = dict(base)
        out.update({'Pregame_xG_Source_SHA256': source_sha256,
                    'Pregame_xG_Fetched_UTC': fetched_utc,
                    'Pregame_xG_SourceDate': games[0]['d'] if games else '',
                    'Pregame_xG_Window_Log': json.dumps(games[:20], separators=(',', ':'), allow_nan=False)})
        for window in (10, 20):
            selected = games[:window]
            values = [g['xg'] for g in selected if g['xg'] is not None]
            if pid in invalid:
                status = 'Invalid or duplicate game identity'
            elif len(values) != len(selected):
                status = 'Missing or invalid game xG'
            elif len(selected) < window:
                status = f'Insufficient history: {len(selected)}/{window}'
            else:
                status = 'Ready'
            out.update({f'Pregame_xG_L{window}_per_game': round(math.fsum(values)/window, 6) if status == 'Ready' else None,
                        f'Pregame_xG_L{window}_Games': len(selected),
                        f'Pregame_xG_L{window}_ValidGames': len(values),
                        f'Pregame_xG_L{window}_Status': status})
        result[pid] = out
    return result


def attach_capture(tracker, recent_form, slate_date, season_start):
    """Add fields after move evaluation, including late-added odds-only players."""
    fallback = empty_capture(slate_date, season_start)
    records = []
    history = tracker.get('Form_Log', pd.Series(index=tracker.index, dtype=object))
    for value, raw_log in zip(tracker.get('Player_ID', pd.Series(index=tracker.index, dtype=object)), history):
        pid = _identity(value)
        data = recent_form.get(pid, {})
        values = {field: data.get(field, fallback[field]) for field in FIELDS}
        # Use the already-fetched official history to expose a lagging xG feed.
        # Players outside that log pool still retain source-only captures.
        try:
            official = json.loads(raw_log) if isinstance(raw_log, str) else raw_log
            expected_season = f'{int(season_start)}-{str(int(season_start)+1)[-2:]}'
            if not isinstance(official, dict) or official.get('season') != expected_season:
                raise ValueError('No current-season NHL history')
            official_dates = [date.fromisoformat(g['d']).isoformat() for g in official['games']]
            if len(set(official_dates)) != len(official_dates) or any(d >= fallback['Pregame_xG_AsOf'] for d in official_dates):
                raise ValueError('Invalid NHL history dates')
            official_dates.sort(reverse=True)
            captured_dates = [g['d'] for g in json.loads(values['Pregame_xG_Window_Log'])]
            for window in (10, 20):
                if not official_dates or not captured_dates:
                    continue
                matched = official_dates[:window] == captured_dates[:window]
                values[f'Pregame_xG_L{window}_NHL_Log_Check'] = 'Matched dates' if matched else 'Source dates mismatch'
                if not matched:
                    values[f'Pregame_xG_L{window}_per_game'] = None
                    values[f'Pregame_xG_L{window}_Status'] = 'Source dates do not match NHL history'
        except (TypeError, ValueError, KeyError):
            pass
        records.append(values)
    extra = pd.DataFrame(records, index=tracker.index, columns=FIELDS)
    # Assignment preserves all existing row order, indices and legacy values.
    return pd.concat([tracker.drop(columns=list(FIELDS), errors='ignore'), extra], axis=1)
