"""SSQ storage and scheduled-job integration tests. No network, no app writes."""
import json
import tempfile
import unittest
from datetime import datetime, date, timezone
from pathlib import Path
from unittest.mock import patch

import ssq_store as ledger
import ssq_morning as job

DAY = "2026-12-18"
PUBLISHED = "2026-12-18T20:03:00Z"


def draft():
    leg = dict(game_id=2026020559, player_id=123, team="DAL", player="Test skater",
               game="DAL@WPG", market="Assists", line=.5,
               start_utc="2026-12-19T01:00:00Z", odds_utc="2026-12-18T19:52:00Z")
    return {"tickets": [dict(odds=115, category="Single", book="Example", legs=[leg],
                             rationale="Test reason", source="https://example.org/")]}


def finals(day, gid, legs):
    return [dict(Date=day, Game_ID=gid, Resolved_Game_ID=gid, Player_ID=123,
                 Resolved_Player_ID=123, Grade_Status="FINAL",
                 StartTimeUTC=legs[0]["start_utc"], Actual_Assists=1)]


class TestSSQStore(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.results = self.root / "results.json"
        with patch.object(ledger, "datetime") as clock, patch.object(ledger, "check_starts"):
            clock.now.return_value = datetime(2026,12,18,20,0,tzinfo=timezone.utc)
            self.path = ledger.freeze(draft(), self.root)
            with self.assertRaises(FileExistsError):
                ledger.freeze(draft(), self.root)
        self.source = self.path.read_bytes()
        self.doc = json.loads(self.source)

    def morning(self, fetch=finals, day="2026-12-19"):
        return job.run(self.root, date.fromisoformat(day), fetch, lambda p: PUBLISHED)

    def test_no_same_day_grading(self):
        self.morning(lambda *a: self.fail("early fetch"), DAY)
        self.assertFalse(self.results.exists())
        tickets, summary = ledger.replay(ledger.local_results(self.root), ledger.local_locks(self.root))
        self.assertEqual(tickets[0]["status"], "PENDING")
        self.assertIsNone(summary[-1]["roi_pct"])
        self.assertAlmostEqual(tickets[0]["be_pct"], 100/2.15)

    def test_repeat_safe_and_correction(self):
        self.assertFalse(self.morning())
        original = self.results.read_bytes()
        totals = json.loads(original)["totals"][-1]
        self.assertEqual(totals["bets"],1)
        self.assertAlmostEqual(totals["roi_pct"], 115)
        self.assertAlmostEqual(totals["be_pct"], 100/2.15)
        self.assertFalse(self.morning())
        self.assertEqual(self.results.read_bytes(), original)
        self.assertTrue(self.morning(lambda *a: []))
        self.assertEqual(self.results.read_bytes(), original)
        self.assertTrue(self.morning(lambda *a: 1/0))
        self.assertEqual(self.results.read_bytes(), original)
        self.morning(lambda *a: [dict(finals(*a)[0], Actual_Assists=0)])
        self.assertEqual(ledger.local_results(self.root)["totals"][-1]["units"], -1)
        self.assertEqual(self.path.read_bytes(), self.source)

    def test_network_retry(self):
        self.assertTrue(self.morning(lambda *a: 1/0))
        self.assertEqual(ledger.local_results(self.root)["totals"][-1]["pending"], 1)
        self.assertFalse(self.morning(day="2026-12-27"))
        self.assertEqual(ledger.local_results(self.root)["totals"][-1]["wins"], 1)

    def test_edit_and_delete_rejected(self):
        self.morning()
        self.doc["tickets"][0]["odds"] = 350
        self.path.write_text(ledger.dump(self.doc), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.morning()
        self.path.rename(self.path.with_suffix(".missing"))
        with self.assertRaises(ValueError):
            self.morning()

    def test_official_schedule(self):
        fixture = {"id": 2026020559, "gameDate": DAY, "gameState": "FUT",
                   "gameScheduleState": "OK", "startTimeUTC": "2026-12-19T01:00:00Z",
                   "homeTeam": {"abbrev": "WPG"}, "awayTeam": {"abbrev": "DAL"}}
        with patch("ssq_official._read", return_value=fixture) as req:
            ledger.check_starts(draft()["tickets"], DAY)
            for change in ({"gameState": "LIVE"}, {"gameScheduleState": "PPD"},
                           {"startTimeUTC": "2026-12-19T02:00:00Z"}, {"id": 999},
                           {"homeTeam": {"abbrev": "MIN"}}):
                req.return_value = dict(fixture, **change)
                with self.assertRaises(ValueError):
                    ledger.check_starts(draft()["tickets"], DAY)

    def test_publication_and_price(self):
        with self.assertRaises(ValueError):
            ledger.check_lock(self.doc, DAY, "2026-12-19T01:00:00Z")
        with self.assertRaises(ValueError):
            ledger.check_lock(self.doc, DAY, "2026-12-18T19:59:00Z")
        leg = self.doc["tickets"][0]["legs"][0]
        leg["odds_utc"] = "2026-12-18T21:00:00Z"
        with self.assertRaises(ValueError):
            ledger.check_lock(self.doc, DAY, PUBLISHED)

    def test_duplicate_across_types(self):
        self.doc["tickets"].append(dict(self.doc["tickets"][0], id="dup", category="Longshot"))
        with self.assertRaises(ValueError):
            ledger.check_lock(self.doc, DAY)

    def test_malformed_source(self):
        self.doc["tickets"][0]["source"] = "on screen"
        with self.assertRaises(ValueError):
            ledger.check_lock(self.doc, DAY)

    def test_second_leg_started(self):
        ticket = self.doc["tickets"][0]
        ticket["category"] = "Parlay"
        ticket["legs"].append(dict(ticket["legs"][0], game_id=3, start_utc="2026-12-18T19:59:00Z"))
        with self.assertRaises(ValueError):
            ledger.check_lock(self.doc, DAY)


if __name__ == "__main__":
    unittest.main()
