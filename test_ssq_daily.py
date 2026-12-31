"""SSQ once-daily grading, independent of today's picks or any hosted job delay."""
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import ssq_morning
from ssq_store import dump, empty_results, local_results
from ssq_tools.daily.prepare_grades import prepare
from test_ssq_reports import fixture, finals
from test_ssq_store import DAY, PUBLISHED

NEXT = date.fromisoformat("2026-12-19")


class DailyGrade(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "ssq"
        doc = fixture()
        self.frozen = {}
        for folder, record in [("reports", doc), ("locks", dict(doc, tickets=doc["tickets"][:1]))]:
            path = self.root / folder / f"{DAY}.json"
            path.parent.mkdir(parents=True)
            self.frozen[path] = dump(record).encode()
            path.write_bytes(self.frozen[path])
        self.output = self.root / "results.json"
        self.output.write_text(dump(empty_results()), encoding="utf8")

    def tearDown(self):
        for path, body in self.frozen.items():
            self.assertEqual(path.read_bytes(), body)

    def stage(self, fetch=finals, today=NEXT):
        return prepare(self.root, "a"*40, today, lambda _: PUBLISHED, fetch)

    def test_off_day_catch_up_then_hosted_skip(self):
        self.assertTrue(self.stage()["changed"])
        data = local_results(self.root)
        self.assertEqual(data["graded_on_ct"], NEXT.isoformat())
        self.assertEqual(data["totals"][-1]["bets"], 1)
        self.assertEqual(data["reports"][DAY]["outcomes"],
                         {"SGP": "Miss", "SGP+": "Hit", "Parlay": "Hit"})
        before = self.output.read_bytes()
        self.assertFalse(ssq_morning.run(self.root, NEXT, lambda *_: self.fail("duplicate"),
                                         lambda _: PUBLISHED, once=True))
        self.assertFalse(self.stage(lambda *_: self.fail("duplicate"))["changed"])
        self.assertEqual(before, self.output.read_bytes())

    def test_missing_game_never_marked_successful(self):
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.stage(lambda *_: [])
        self.assertNotIn("graded_on_ct", local_results(self.root))
        self.assertFalse((self.root.parent / "verified.json").exists())
        self.assertEqual(local_results(self.root)["totals"][-1]["pending"], 1)
        self.assertEqual(local_results(self.root)["totals"][-1]["losses"], 0)

    def test_unresolved_player_never_charged(self):
        def missing(*args):
            return [dict(r, Grade_Status="NO_PLAYER") if r["Player_ID"] == 123 else r
                    for r in finals(*args)]
        self.stage(missing)
        data = local_results(self.root)
        self.assertEqual(data["totals"][-1]["pending"], 1)
        self.assertEqual(data["totals"][-1]["units"], 0)
        self.assertEqual(data["reports"][DAY]["outcomes"]["SGP"], "Pending")
        self.stage(today=date(2026, 12, 20))
        self.assertEqual(local_results(self.root)["totals"][-1]["wins"], 1)

    def test_report_gap_is_detected_even_if_priced_ledger_is_current(self):
        self.stage()
        data = local_results(self.root)
        del data["reports"][DAY]
        self.output.write_text(dump(data), encoding="utf8")
        self.assertTrue(self.stage()["changed"])
        self.assertIn(DAY, local_results(self.root)["reports"])

    def test_today_never_graded(self):
        self.assertFalse(self.stage(lambda *_: self.fail("too early"), date.fromisoformat(DAY))["changed"])
        self.assertFalse(local_results(self.root)["slates"])

    def test_inconsistent_saved_totals_fail_closed(self):
        self.stage()
        data = local_results(self.root)
        data["totals"][-1]["bets"] += 1
        self.output.write_text(dump(data), encoding="utf8")
        with self.assertRaises(ValueError):
            self.stage()

