"""Recover missing PP table context without modifying the frozen tracker."""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

import pandas as pd

from pp_pk_windows import COLUMNS, columns

FIELDS = ('Team_PPO_PG', 'Team_PP_Time_PG', 'Team_PPO_GP',
          'Opp_PKO_PG', 'Opp_PK_Time_PG', 'Opp_PK_GA_PG', 'Opp_PKO_GP',
          'NHL_Opp_PK_Success_pct')


def needs_recovery(frame):
    if frame.empty:
        return False
    return (any(field not in frame or pd.to_numeric(frame[field], errors='coerce').isna().any()
                for field in FIELDS)
            or any(any(value is None for value in columns(row).values())
                   for row in frame.to_dict('records')))


def official_context(before_day, reports, codes):
    prepared = {}
    season_start = int(before_day[:4]) - (before_day[5:7] < '07')
    for name in ('powerplay', 'penaltykill'):
        data = reports[name].copy()
        data = data.loc[data.gameDate.astype(str).str[:10].lt(before_day)]
        if (data.empty or data.duplicated(['teamId', 'gameId']).any()
                or not data.gameId.astype(str).str.startswith(f'{season_start}02').all()):
            raise ValueError('Invalid PP recovery game identity')
        data['Team'] = data.teamId.map(codes)
        if data.Team.isna().any():
            raise ValueError('Unmapped team in official PP recovery')
        prepared[name] = data.sort_values(['gameDate', 'gameId'])
    pp, pk = prepared['powerplay'], prepared['penaltykill']
    if set(zip(pp.teamId, pp.gameId, pp.gameDate)) != set(zip(pk.teamId, pk.gameId, pk.gameDate)):
        raise ValueError('PP recovery reports cover different games')
    teams = {}
    for code, data in pp.groupby('Team'):
        gp = len(data)
        teams[code] = dict(Team_PPO_PG=float(data.ppOpportunities.sum()/gp),
                           Team_PP_Time_PG=float(data.ppTimeOnIcePerGame.sum()/gp/60),
                           Team_PPO_GP=gp)
    for code, data in pk.groupby('Team'):
        gp = len(data)
        teams[code].update(Opp_PKO_PG=float(data.timesShorthanded.sum()/gp),
                           Opp_PK_Time_PG=float(data.pkTimeOnIcePerGame.sum()/gp/60),
                           Opp_PK_GA_PG=float(data.ppGoalsAgainst.sum()/gp),
                           Opp_PKO_GP=gp)
        for window, size in (('L5', 5), ('L10', 10), ('season', gp)):
            if gp < size:
                continue
            rows = data.tail(size)
            opps = int(rows.timesShorthanded.sum())
            goals = int(rows.ppGoalsAgainst.sum())
            if opps <= 0 or not 0 <= goals <= opps:
                continue
            values = teams[code]
            values[f'Opp PK {window} %'] = 100*(opps-goals)/opps
            values[f'Opp PK {window} record'] = f'{opps-goals}/{opps} killed · {goals} GA'
            values[f'Opp PK {window} opportunities/g'] = opps/size
            if window == 'season':
                values['NHL_Opp_PK_Success_pct'] = values[f'Opp PK {window} %']
    return teams


@lru_cache(maxsize=1)
def _verified_snapshot():
    path = Path(__file__).with_name('pp_pk_recovery_snapshot.json')
    return json.loads(path.read_text(encoding='utf-8'))


def verified_context(before_day):
    snapshot = _verified_snapshot()
    return snapshot['teams'] if snapshot['verified_through'] < before_day == snapshot['as_of'] else None


def recover_missing(frame, before_day, teams):
    if set(frame.Date.astype(str).str[:10]) != {before_day}:
        raise ValueError('PP recovery requires the exact saved slate date')
    out = frame.copy()
    for field in FIELDS:
        key = 'Team' if field.startswith('Team_') else 'Opp'
        fresh = out[key].map(lambda code: teams.get(str(code).upper(), {}).get(field))
        old = pd.to_numeric(out[field], errors='coerce') if field in out else pd.Series(float('nan'), index=out.index)
        out[field] = old.where(old.notna(), fresh)
    return out


def recover_quote_windows(quotes, frame, teams):
    opponents = frame.drop_duplicates('Team').set_index('Team')['Opp']
    fallback = quotes['Team'].map(opponents).map(lambda code: teams.get(str(code).upper(), {}))
    for window in ('L5', 'L10', 'season'):
        pct = f'Opp PK {window} %'
        current_pct = pd.to_numeric(quotes[pct], errors='coerce')
        fresh_pct = pd.to_numeric(fallback.map(lambda team: team.get(pct)), errors='coerce')
        compatible = current_pct.isna() | (current_pct - fresh_pct).abs().lt(1e-6)
        for field in COLUMNS:
            if field.startswith(f'Opp PK {window} '):
                missing = compatible & quotes[field].isna()
                quotes[field] = quotes[field].where(~missing, fallback.map(lambda team: team.get(field)))
