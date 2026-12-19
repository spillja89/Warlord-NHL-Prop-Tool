"""Synthetic, self-contained tests for the SSQ report and its separate settlement."""
from datetime import date
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import ssq_morning
from ssq_reports import check_report, evaluate
from ssq_store import dump, local_results
from test_ssq_store import draft, DAY, PUBLISHED


def fixture():
    lock = f"{DAY}T20:00:00Z"
    tickets = []
    for i, game in enumerate(("DAL@WPG", "DAL@WPG", "DAL@WPG", "MTL@MIN", "LAK@CBJ")):
        t = draft()["tickets"][0]
        t.update(id=str(i), date=DAY, locked_utc=lock, hits=[4, 8, 15])
        t["legs"][0].update(player_id=123+i, team=game[:3], game=game,
                             game_id=2026020559+max(0, i-2))
        tickets.append(t)
    combos = [{"kind": name, "refs": list(ids)} for name, ids in
              [("SGP", "012"), ("SGP+", "013"), ("Parlay", "034")]]
    return dict(schema=1, date=DAY, locked_utc=lock, tickets=tickets, top=["0"],
                extra=["1", "2", "3", "4"], combos=combos)


def finals(day, gid, legs):
    return [dict(Date=day, Game_ID=gid, Resolved_Game_ID=gid, Player_ID=t["player_id"],
                 Resolved_Player_ID=t["player_id"], Grade_Status="FINAL",
                 StartTimeUTC=t["start_utc"], Actual_Assists=int(t["player_id"] != 125))
            for t in legs]


class Reports(unittest.TestCase):
    def test_layout(self):
        d = fixture()
        self.assertEqual(set(evaluate(d)[1].values()), {"Pending"})
        d["combos"][1]["refs"] = list("134")
        with self.assertRaises(ValueError):
            check_report(d, DAY)

    def test_mixed_books(self):
        d = fixture()
        d["tickets"][0]["book"] = "Another"
        with self.assertRaises(ValueError):
            check_report(d, DAY)

    def test_late_publication(self):
        with self.assertRaises(ValueError):
            check_report(fixture(), DAY, "2026-12-19T01:00:00Z")

    def test_report_stays_out_of_units_and_repeat_is_identical(self):
        d = fixture()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder, doc in (("reports", d), ("locks", dict(d, tickets=d["tickets"][:1]))):
                (root / folder).mkdir()
                (root / folder / f"{DAY}.json").write_text(dump(doc), encoding="utf8")
            def run(day):
                self.assertFalse(ssq_morning.run(root, date.fromisoformat(day), finals, lambda _: PUBLISHED))
            run(DAY)
            self.assertFalse((root / "results.json").exists())
            run("2026-12-19")
            state = local_results(root)
            self.assertEqual(state["totals"][-1]["bets"], 1)
            self.assertAlmostEqual(state["totals"][-1]["units"], 1.15)
            self.assertEqual(state["reports"][DAY]["outcomes"],
                             {"SGP": "Miss", "SGP+": "Hit", "Parlay": "Hit"})
            run("2026-12-19")
            self.assertEqual(state, local_results(root))
