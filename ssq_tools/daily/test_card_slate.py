"""Full local seal round trip using synthetic lines and mocked time and NHL endpoints."""

from datetime import datetime
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import sys
from tempfile import TemporaryDirectory
import csv

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_rank import fixture, DAY, T, START
import rank, card, ssq_reports, ssq_store
from ssq_grading import _utc


class Clock(datetime):
    @classmethod
    def now(cls, tz=None):
        return _utc("2026-12-28T14:18:01Z").astimezone(tz)


def materialize(root):
    folder = root / "research" / DAY
    folder.mkdir(parents=True)
    scan, data = fixture()
    for name, fields, k in [
        ("skater_splits", ["id", "window", "strength"], "sk"),
        ("team_splits", ["team", "window", "strength"], "tm"),
        ("official_pp", ["team", "window", "side"], "pp"),
    ]:
        with (folder / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
            out = csv.DictWriter(f, fieldnames=fields + list(next(iter(data[k].values()))))
            out.writeheader()
            for key, row in data[k].items():
                out.writerow(dict(zip(fields, key), **row))
    for file, payload in [
        ("players", data["players"]),
        ("sources", {"cutoff_exclusive": DAY}),
        ("rankings", rank.build(scan, data, T)),
    ]:
        rank.write_new(folder / (file + ".json"), payload)
    o = scan["offers"][0]
    p = dict(
        o,
        key="a",
        category="Single",
        why="Test only",
        tag="Test",
        lines=o["url"],
        sections=[["One", "Breakdown"], ["Two", "Other"]],
        value="Synthetic",
        risk="Test",
    )
    return dict(date=DAY, props=[p], top=["a"], combos=[])


class Pipeline(TestCase):
    def test_roundtrip_and_no_overwrite(self):
        with TemporaryDirectory() as td, patch.object(card, "HERE", Path(td)), patch.object(
            ssq_reports, "datetime", Clock
        ), patch.object(ssq_store, "datetime", Clock), patch.object(card, "datetime", Clock), patch.object(
            ssq_reports, "check_starts"
        ), patch.object(
            ssq_store, "check_starts"
        ), patch.object(
            card, "check_starts"
        ) as final:
            plan = materialize(Path(td))
            card.stage(plan, DAY, False)
            out = Path(td) / "staged" / DAY / "ssq"
            self.assertFalse(out.exists())
            card.stage(plan, DAY, True)
            self.assertEqual(4, final.call_count)
            self.assertEqual(len(list(out.glob("*/*"))), 6)
            before = {f: f.read_bytes() for f in out.glob("*/*")}
            card.verify(out, DAY, "2026-12-28T14:19:01Z")
            self.assertTrue(
                all("Pregame rankings" in p.read_text(encoding="utf8") for p in out.glob("*/*.html"))
            )
            with self.assertRaises(ValueError):
                card.stage(plan, DAY, True)
            plan["props"][0]["price"] += 5
            with self.assertRaises(ValueError):
                card.stage(plan, DAY, False)
            self.assertEqual(before, {f: f.read_bytes() for f in out.glob("*/*")})
