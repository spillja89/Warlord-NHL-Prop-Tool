"""Read-only record checkpoints, independent of move-kit and grade identities."""
import base64
import gzip
import hashlib
import json
from functools import lru_cache
from pathlib import Path

CHECKPOINT_THROUGH = '2026-12-12'
RELEASE_DATE = '2026-12-13'
SOURCE_GENERATION = '5545c191fb1bf0087fb84132d1927c0c71725f4297a1d796f589dfd6b5cfe560'

# Rule kits keep their own version. These labels identify the combined records.
RECORD_VERSIONS = {
    'Goals .5': 'V5',
    'Assists .5': 'V4',
    'Points .5': 'V7',
    'Points 1.5': 'V6',
    'Shots 2.5': 'V4',
    'Power Play .5': 'V4',
}


def move_identity(row):
    """A different definition cannot inherit this checkpoint."""
    fields = ('key', 'name', 'rule', 'kit_version', 'line', 'original_hits', 'original_plays')
    encoded = json.dumps([row.get(field) for field in fields], ensure_ascii=True, separators=(',', ':'))
    return hashlib.sha256(encoded.encode()).hexdigest()


@lru_cache(maxsize=1)
def load_checkpoints():
    path = Path(__file__).with_name('card_record_checkpoints.b64')
    try:
        data = json.loads(gzip.decompress(base64.b64decode(path.read_bytes())))
        if data['through'] == CHECKPOINT_THROUGH and data['source_generation'] == SOURCE_GENERATION:
            return data['moves']
    except (OSError, ValueError, TypeError, KeyError, EOFError):
        pass
    return {}


def checkpoint_for(row, through=None):
    """Resolve an exact record and reject a stale grade generation when dated."""
    if not row or (through and through < CHECKPOINT_THROUGH):
        return None
    checkpoint = load_checkpoints().get(row.get('key'))
    if checkpoint and checkpoint['identity'] == move_identity(row):
        return checkpoint
    return None


def record_version(row, through=None):
    checkpoint = checkpoint_for(row, through)
    if not checkpoint:
        return ''
    prop = checkpoint['prop']
    if through is None:
        from card_return_store import load_records
        filename = {
            'Goals .5': 'goal_return_records.json',
            'Assists .5': 'assist_return_records.json',
            'Points .5': 'points_return_records.json',
            'Points 1.5': 'points_return_records.json',
            'Shots 2.5': 'special_return_records.json',
            'Power Play .5': 'special_return_records.json',
        }[prop]
        through = load_records(Path(__file__).with_name(filename)).get('full_through')
    return prop_record_version(prop, through)


def prop_record_version(prop, through):
    if through and through >= CHECKPOINT_THROUGH and load_checkpoints():
        return RECORD_VERSIONS.get(prop, '')
    return ''
