"""Preserve server-generated pregame captures independently of the latest board.

No move is evaluated here. Stored tags, lines and prices come from the completed
model output. Started games can only be restored from an earlier frozen capture.
"""
from __future__ import annotations

from datetime import date, datetime, timezone
from hashlib import sha256
from pathlib import Path
import gzip, io, json, threading
import pandas as pd

VERSION = 'pregame-archive-2026-11-30-v1'
MAX_BYTES = 25 * 1024 * 1024
_LOCK = threading.RLock()


def frame_from_bytes(content):
    if not isinstance(content, bytes) or not content or len(content) > MAX_BYTES:
        raise ValueError('Invalid pregame archive size')
    return pd.read_csv(io.BytesIO(content), low_memory=False, float_precision='round_trip')


def frame_bytes(frame):
    return frame.to_csv(index=False).encode('utf-8')


def validate_frozen(frame, day=None):
    if frame.empty:
        return frame
    required = {'Date', 'Game', 'Team', 'Player', 'StartTimeUTC', 'Frozen_At_UTC',
                'Snapshot_Built_UTC', 'Fired_Moves', 'Move_Kit_Version'}
    if not required.issubset(frame):
        raise ValueError('Pregame archive is missing source provenance')
    days = set(frame.Date.astype(str))
    if len(days) != 1 or (day is not None and days != {str(day)}):
        raise ValueError('Pregame archive has the wrong date')
    start = pd.to_datetime(frame.StartTimeUTC, utc=True, errors='coerce')
    frozen = pd.to_datetime(frame.Frozen_At_UTC, utc=True, errors='coerce')
    built = pd.to_datetime(frame.Snapshot_Built_UTC, utc=True, errors='coerce')
    if start.isna().any() or frozen.isna().any() or built.isna().any() or not ((built <= frozen) & (frozen < start)).all():
        raise ValueError('Pregame archive contains a late or invalid capture')
    # Validate captured provenance only. Looking old keys up in today's rule
    # catalog would make a later patch invalidate a genuine old capture.
    for row in frame.to_dict('records'):
        captured = pd.Timestamp(row['Frozen_At_UTC'])
        start_at = pd.Timestamp(row['StartTimeUTC'])
        tags=json.loads(row['Fired_Moves'])
        if not isinstance(tags,list) or any(not isinstance(tag,dict) for tag in tags):
            raise ValueError('Invalid frozen move tags')
        if 'Return_Fired_Moves' in row:
            quote=pd.to_datetime(row.get('Odds_Checked_UTC'),utc=True,errors='coerce')
            evaluated=pd.to_datetime(row.get('Return_Evaluated_UTC'),utc=True,errors='coerce')
            if pd.isna(quote) or pd.isna(evaluated) or not (quote < start_at and evaluated <= captured and evaluated < start_at):
                raise ValueError('Return tags or prices were not captured pregame')
            returns=json.loads(row['Return_Fired_Moves'])
            if not isinstance(returns,list):raise ValueError('Invalid frozen return tags')
            for tag in returns:
                if not isinstance(tag,dict) or not all(tag.get(k) for k in ('file','key','market','book')) or not {'rule','kit_version','line','odds'}.issubset(tag):
                    raise ValueError('Invalid frozen return identity')
                odds=float(tag.get('odds',0))
                if not (100 <= abs(odds) < float('inf')):raise ValueError('Invalid frozen return price')
        if 'PP_Fired_Moves' in row:
            from pp_tracking import CAPTURED, frozen_pp_tags
            evaluated=pd.to_datetime(row.get('PP_Tracking_Evaluated_UTC'),utc=True,errors='coerce')
            if row.get('PP_Tracking_Mode')!=CAPTURED or pd.isna(evaluated) or not (evaluated <= captured and evaluated < start_at):
                raise ValueError('PPP tags were not captured pregame')
            if not isinstance(json.loads(row['PP_Move_Catalog']),list):raise ValueError('Invalid captured PPP catalog')
            frozen_pp_tags(row)
    return frame


def merge_frozen(previous, incoming):
    """Latest genuine capture per player; an older process cannot overwrite it."""
    if incoming.empty:
        return validate_frozen(previous).copy()
    validate_frozen(incoming)
    if previous.empty:
        combined = incoming.copy()
    else:
        validate_frozen(previous, incoming.Date.iloc[0])
        combined = pd.concat([previous, incoming], ignore_index=True).copy()
    ids = ['Game_ID', 'Player_ID']
    key = ids if all(c in combined for c in ids) and combined[ids].notna().all().all() else ['Date', 'Game', 'Team', 'Player']
    # Stable merges retain the existing row on an exactly equal capture time.
    combined['_archive_time'] = pd.to_datetime(combined.Frozen_At_UTC, utc=True)
    combined['_source_time'] = pd.to_datetime(combined.Snapshot_Built_UTC, utc=True)
    combined = combined.sort_values(['_source_time','_archive_time'], kind='stable').drop_duplicates(key, keep='last')
    return combined.drop(columns=['_archive_time','_source_time']).sort_values(['Game', 'Team', 'Player']).reset_index(drop=True)


def capture_local(tracker_path, now=None):
    """Called once on model completion, before the latest-board pointer advances."""
    from freeze_daily_slate import freeze_rows
    from slate_snapshot_store import atomic_tracker_csv
    now = now or datetime.now(timezone.utc)
    current = frame_from_bytes(Path(tracker_path).read_bytes())
    if current.empty or current.Date.nunique() != 1:
        raise ValueError('Cannot capture an empty or mixed slate')
    day = date.fromisoformat(str(current.Date.iloc[0]))
    destination = Path(tracker_path).parent / 'slates' / f'tracker_{day}.csv'
    with _LOCK:
        previous = frame_from_bytes(destination.read_bytes()) if destination.is_file() else pd.DataFrame()
        eligible = freeze_rows(current, pd.DataFrame(), now)
        result = merge_frozen(previous, eligible)
        if not result.empty:
            atomic_tracker_csv(result, destination)
    return dict(path=str(destination), rows=len(result), games=sorted(result.Game.unique()) if len(result) else [], new_rows=len(eligible))


def ensure_tables(cursor):
    cursor.execute('''CREATE TABLE IF NOT EXISTS warlord_pregame_runs (
        source_sha256 text PRIMARY KEY, slate_date date NOT NULL, model_season text NOT NULL,
        captured_at timestamptz NOT NULL, sha256 text NOT NULL,
        row_count integer NOT NULL CHECK(row_count>0), payload bytea NOT NULL)''')
    cursor.execute('''CREATE TABLE IF NOT EXISTS warlord_pregame_slates (
        slate_date date NOT NULL, model_season text NOT NULL, sha256 text NOT NULL,
        row_count integer NOT NULL CHECK(row_count>0), payload bytea NOT NULL,
        saved_at timestamptz NOT NULL DEFAULT now(), PRIMARY KEY(slate_date,model_season))''')


def unpack(payload, digest, day):
    if len(payload) > MAX_BYTES:
        raise ValueError('Stored pregame archive too large')
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(bytes(payload))) as zipped:
            content = zipped.read(MAX_BYTES + 1)
    except (OSError, EOFError):
        raise ValueError('Unreadable pregame archive') from None
    if len(content) > MAX_BYTES or sha256(content).hexdigest() != digest:
        raise ValueError('Pregame archive checksum mismatch')
    return validate_frozen(frame_from_bytes(content), day)


def save_capture(cursor, snapshot, *, now=None, local_frozen=None):
    """Runs in the SAME transaction as the latest snapshot backup."""
    from freeze_daily_slate import freeze_rows
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None or snapshot.built_at > now:
        raise ValueError('Invalid capture clock')
    ensure_tables(cursor)
    day, season = snapshot.slate_date, snapshot.season
    cursor.execute('SELECT pg_advisory_xact_lock(hashtext(%s))', (f'warlord-pregame:{day}:{season}',))
    cursor.execute('SELECT sha256,payload FROM warlord_pregame_slates WHERE slate_date=%s AND model_season=%s', (day,season))
    stored = cursor.fetchone()
    previous = unpack(stored[1], stored[0], day) if stored else pd.DataFrame()
    if local_frozen is not None:
        previous = merge_frozen(previous, validate_frozen(frame_from_bytes(local_frozen), day))
    cursor.execute('SELECT sha256,payload FROM warlord_pregame_runs WHERE source_sha256=%s', (snapshot.sha,))
    existing_run = cursor.fetchone()
    if existing_run:
        eligible = unpack(existing_run[1], existing_run[0], day)
    else:
        eligible = freeze_rows(frame_from_bytes(snapshot.content), pd.DataFrame(), now)
        if not eligible.empty:
            validate_frozen(eligible, day)
            raw = frame_bytes(eligible)
            cursor.execute('''INSERT INTO warlord_pregame_runs
                (source_sha256,slate_date,model_season,captured_at,sha256,row_count,payload)
                VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT(source_sha256) DO NOTHING''',
                (snapshot.sha,day,season,now,sha256(raw).hexdigest(),len(eligible),gzip.compress(raw,mtime=0)))
    merged = merge_frozen(previous, eligible)
    if merged.empty:
        return dict(ok=True, rows=0, games=[], new_rows=0, message='No games remained pregame when this run completed.')
    raw = frame_bytes(merged); digest = sha256(raw).hexdigest()
    cursor.execute('''INSERT INTO warlord_pregame_slates
        (slate_date,model_season,sha256,row_count,payload) VALUES (%s,%s,%s,%s,%s)
        ON CONFLICT(slate_date,model_season) DO UPDATE SET
        sha256=EXCLUDED.sha256,row_count=EXCLUDED.row_count,payload=EXCLUDED.payload,saved_at=now()
        WHERE warlord_pregame_slates.sha256<>EXCLUDED.sha256''',
        (day,season,digest,len(merged),gzip.compress(raw,mtime=0)))
    cursor.execute('SELECT sha256,row_count FROM warlord_pregame_slates WHERE slate_date=%s AND model_season=%s', (day,season))
    verified = cursor.fetchone()
    if not verified or verified != (digest,len(merged)):
        raise ValueError('Pregame save was not verified')
    return dict(ok=True, rows=len(merged), games=sorted(merged.Game.unique()), new_rows=len(eligible), sha=digest,
                message='Pregame archive saved; earlier games preserved.')


def restore_day(database_url, day, output_dir, *, connect=None):
    """Restore archived rows with their ORIGINAL timestamps; never refreeze today."""
    from ledger_store import _connect
    from slate_snapshot_store import atomic_tracker_csv
    day = date.fromisoformat(str(day)); year = day.year if day.month >= 7 else day.year-1
    season = f'{year}-{year+1}'
    with (connect or (lambda:_connect(database_url)))() as conn, conn.cursor() as cur:
        cur.execute("SET LOCAL statement_timeout = '6s'")
        ensure_tables(cur)
        cur.execute('SELECT sha256,payload FROM warlord_pregame_slates WHERE slate_date=%s AND model_season=%s', (day,season))
        stored = cur.fetchone()
    if not stored:
        return dict(ok=True, restored=False, rows=0, games=[])
    incoming = unpack(stored[1], stored[0], day)
    destination = Path(output_dir)/'slates'/f'tracker_{day}.csv'
    with _LOCK:
        old = frame_from_bytes(destination.read_bytes()) if destination.exists() else pd.DataFrame()
        merged = merge_frozen(old, incoming)
        # Avoid changing CSV bytes/source hashes on an idempotent recovery.
        if old.empty or not old.fillna('').equals(merged.fillna('')):
            atomic_tracker_csv(merged, destination)
    return dict(ok=True, restored=True, rows=len(merged), games=sorted(merged.Game.unique()))


def main():
    import argparse, os
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--date', required=True)
    parser.add_argument('--output-dir', type=Path, default=Path('output'))
    args=parser.parse_args()
    database_url=os.environ.get('WARLORD_LEDGER_DATABASE_URL','')
    if not database_url:
        raise SystemExit('Pregame archive storage is not connected to Actions. Configure WARLORD_LEDGER_DATABASE_URL; no model rerun is needed.')
    try:
        result=restore_day(database_url,args.date,args.output_dir)
    except Exception:
        raise SystemExit('Secure pregame archive recovery failed; no credentials or rows were logged. Existing frozen files were preserved.') from None
    print(json.dumps({'date':args.date,**result}))


if __name__ == '__main__':
    main()
