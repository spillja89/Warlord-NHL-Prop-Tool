"""Display/research only: exact-line form from saved pregame regular-season logs."""
from datetime import date
from html import escape
from functools import lru_cache
import json
import math

VERSION = 'player-recent-form-2026-11-30-v1'

def _integer(value):
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
        return int(value) if math.isfinite(value) and value >= 0 and value.is_integer() else None
    except (ValueError, TypeError, OverflowError):
        return None

@lru_cache(maxsize=2048)
def _games(raw, day):
    try:
        slate = date.fromisoformat(day)
        data = json.loads(raw)
        year = slate.year if slate.month >= 7 else slate.year - 1
        season = f'{year}-{str(year + 1)[2:]}'
        if not isinstance(data, dict) or data.get('season') != season or not isinstance(data.get('games'), list):
            return None
    except (ValueError, TypeError):
        return None
    by_day = {}
    for item in data['games']:
        if not isinstance(item, dict):
            continue
        day_value = str(item.get('d') or '')
        try:
            played = date.fromisoformat(day_value)
        except ValueError:
            continue
        if not (date(year, 7, 1) <= played < slate):
            continue
        values = tuple(_integer(item.get(k)) for k in ('g', 'a', 's', 'pp'))
        if day_value in by_day and by_day[day_value] != values:
            by_day[day_value] = (None,) * 4
        else:
            by_day.setdefault(day_value, values)
    return tuple((d, *v) for d, v in sorted(by_day.items(), reverse=True)[:10])

def recent_form(raw, market, line, day):
    try:
        line = float(line)
        if not math.isfinite(line) or line < 0 or market not in ('Goal', 'Assists', 'Points', 'SOG', 'PPP'):
            return None
        if isinstance(raw, dict):
            raw = json.dumps(raw, sort_keys=True)
        games = _games(raw, str(day)[:10])
    except (ValueError, TypeError):
        return None
    if not games:
        return None
    values = []
    for d, g, a, s, pp in games:
        value = {'Goal': g, 'Assists': a, 'SOG': s, 'PPP': pp}.get(market)
        if market == 'Points':
            value = g + a if g is not None and a is not None else None
        values.append((d, value))
    result = {'line': line, 'dates': [d for d, _ in values]}
    for window in (5, 10):
        sample = values[:window]
        known = [v for _, v in sample if v is not None]
        average = sum(known) / len(known) if known else None
        hits = sum(v > line for v in known)
        result[f'l{window}'] = dict(hits=hits, known=len(known), games=len(sample), missing=len(sample)-len(known),
            complete=len(sample)==window and len(known)==window,
            rate=100*hits/len(known) if known else None, average=average,
            gap=average-line if average is not None else None)
    return result

def form_summary_html(raw, market, line, day):
    form = recent_form(raw, market, line, day)
    if not form:
        return '<section class="pr-form" aria-label="Player recent form"><b>PLAYER FORM</b><span>Pregame L5 / L10 unavailable</span></section>'
    tiles = []
    for window in (5, 10):
        s = form[f'l{window}']
        value = f'{s["hits"]}/{s["known"]} · {s["rate"]:.0f}%' if s['known'] else 'Unavailable'
        note = f'{s["missing"]} missing' if s['missing'] else f'{s["games"]} games' if s['games'] < window else 'games hit'
        tiles.append(f'<div><small>L{window} HIT RATE</small><strong>{escape(value)}</strong><span>{escape(note)}</span></div>')
    s = form['l10']
    avg = f'{s["average"]:.2f}' if s['average'] is not None else '—'
    gap = f'{s["gap"]:+.2f}' if s['gap'] is not None else '—'
    tiles.append(f'<div><small>L10 AVG / LINE</small><strong>{avg} / {form["line"]:g}</strong><span>{gap} vs line · {s["known"]} games</span></div>')
    help_text = ('This player’s completed games before the slate, against this exact Over line. L10 average is the stat per game; '
                 'the signed difference compares that average with today’s line. Missing games are shown, not counted as misses. '
                 'Player form is separate from the move’s multi-player record. This display changes no gates or rankings.')
    return (f'<section class="pr-form" aria-label="Player recent form" title="{escape(help_text, quote=True)}">'
            f'<b>PLAYER FORM · OVER {form["line"]:g} {escape(market.upper())}</b><div class="pr-tiles">'
            + ''.join(tiles) + '</div></section>')

CSS = '''.pr-form{margin:9px 0;padding:8px;background:#111d2f;border:1px solid #536780;border-radius:7px;color:#dce8f6;font:12px/1.4 Arial,sans-serif;min-width:0}.pr-form>b{display:block;font-size:11px;color:#dfcb96;margin-bottom:5px}.pr-tiles{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:6px}.pr-tiles>div{min-width:0;padding:6px;background:#1b2a40;border-radius:4px}.pr-tiles small,.pr-tiles strong,.pr-tiles span{display:block;overflow-wrap:anywhere}.pr-tiles small{font-size:9px;color:#b9cbe1}.pr-tiles strong{font-size:14px;color:#fff;margin:3px 0}.pr-tiles span{font-size:10px;color:#c8d8e9}@media(max-width:380px){.pr-tiles strong{font-size:12px}.pr-tiles>div{padding:4px}}'''
