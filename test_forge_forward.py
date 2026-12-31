"""Offline tests with in-memory CSVs. No live files or network calls."""
import csv
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import forge_forward as ff

RULES = [dict(name=f"Test{i}", market=m, line=line) for i, (m, line) in enumerate(
    [("Goal", .5), ("Assists", .5), ("Points", .5), ("Points", 1.5), ("SOG", 2.5), ("PPP", .5)])]
TAGS = [[r["name"], r["market"], r["line"], p, "Book"] for r, p in zip(
    RULES, [150, -125, -150, 220, 100, 300])]


def row(tags=TAGS, **updates):
    base = dict(Date="2027-01-01", Game_ID="101", Player_ID="10",
                Resolved_Game_ID="101.0", Resolved_Player_ID="10.0",
                Grade_Status="FINAL", H2_Version="h2-20261231-v1",
                Odds_Checked_UTC="2027-01-01T23:00:00Z", H2_UTC="2027-01-02T00:00:00+00:00",
                Frozen_At_UTC="2027-01-02T00:01:00Z", StartTimeUTC="2027-01-02T01:00:00Z",
                H2_Matches=json.dumps(tags), Actual_Goal=0, Actual_Assists=1,
                Actual_Points=1, Actual_SOG=3, Actual_PPP=1)
    return {**base, **updates}


def replay(rows, day="2027-01-02"):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=sorted({k for r in rows for k in r}))
    writer.writeheader()
    writer.writerows(rows)
    read = ff.pd.read_csv
    files = [Path(f"tracker_{d}_GRADED.csv") for d in
             ("2027-01-02", "2026-12-31", "2027-01-01", "2027-01-03")]
    def reader(path, **kwargs):
        assert path == files[2], "Attempted to read an ineligible date"
        return read(io.StringIO(buf.getvalue()), **kwargs)
    ff._rows.cache_clear()
    with patch.object(Path, "glob", return_value=files), patch.object(Path, "stat",
            return_value=SimpleNamespace(st_mtime_ns=10, st_size=999)), patch.object(
            ff.pd, "read_csv", side_effect=reader):
        return ff.read_forward(day, RULES)


class ForwardTests(unittest.TestCase):
    def tearDown(self):
        ff._rows.cache_clear()

    def test_exact_lines_and_all_six_markets(self):
        metrics, dates, issues = replay([row(), row()])
        self.assertEqual((dates, issues), (["2027-01-01"], []))
        self.assertEqual([m["hits"] for m in metrics.values()], [0, 1, 1, 0, 1, 1])
        self.assertTrue(all(m["n"] == 1 for m in metrics.values()))
        self.assertEqual(metrics["Test1"]["units"], .8)
        self.assertEqual(metrics["Test3"]["units"], -1)
        self.assertEqual(metrics["Test5"]["be"], .25)

    def test_unresolved_and_average_be(self):
        more = row([["Test0", "Goal", .5, -200, "Book"]], Player_ID=40,
                   Resolved_Player_ID=40, Actual_Goal=1)
        a = [row(), more, row(Game_ID=102, Resolved_Game_ID=102, Actual_Goal=1)]
        for i, changes in enumerate([dict(Grade_Status="NO_PLAYER"), dict(Grade_Status="PENDING_GAME"),
                dict(Resolved_Game_ID=30), dict(Resolved_Player_ID=91), dict(Actual_Goal=""),
                dict(Actual_Goal="-1"), dict(Actual_Goal="1.5")]):
            a.append(row(Player_ID=20+i, **{"Resolved_Player_ID": 20+i, **changes}))
        metrics, _, issues = replay(a)
        m = metrics["Test0"]
        self.assertTrue(issues)
        self.assertEqual((m["pending"], m["n"], m["hits"], m["games"], m["players"]), (7, 3, 2, 2, 2))
        self.assertAlmostEqual(m["units"], 1)
        self.assertAlmostEqual(m["roi"], 1 / 3)
        self.assertAlmostEqual(m["be"], (.4 + .4 + 2 / 3) / 3)

    def test_reject_bad_provenance_and_invalid_tags(self):
        for changes in [dict(H2_Version="old"), dict(Date="2027-01-02"), dict(H2_Matches="{"),
                        dict(H2_Matches="null"), dict(Frozen_At_UTC=row()["StartTimeUTC"]),
                        dict(H2_UTC="2027-01-02T00:02:00Z"), dict(H2_UTC="2027-01-02T00:00:00"),
                        dict(Odds_Checked_UTC="2027-01-02T00:00:01Z"), dict(Game_ID="101.2"),
                        dict(Odds_Name_Ambiguous="True"), dict(Lineup_Status="Not Dressed")]:
            with self.subTest(changes=changes):
                metrics, dates, issues = replay([row(**changes)])
                self.assertTrue(issues)
                self.assertFalse(dates)
                self.assertFalse(any(m["n"] for m in metrics.values()))
        for idx, invalid in [(0, "unknown"), (1, "Points"), (2, 1.5), (3, -90),
                             (3, float("nan")), (3, "115"), (4, "")]:
            tag = TAGS[0].copy()
            tag[idx] = invalid
            metrics, _, issues = replay([row([tag])])
            self.assertEqual(metrics["Test0"]["n"], 0)
            self.assertTrue(issues)

    def test_duplicate_conflict_is_not_a_win_or_a_loss(self):
        metrics, _, issues = replay([row(), row(Actual_PPP=0), row()])
        self.assertTrue(issues)
        self.assertEqual(metrics["Test5"]["pending"], 1)
        self.assertIsNone(metrics["Test5"]["roi"])
        self.assertEqual(metrics["Test0"]["n"], 1)

    def test_empty_and_cutoffs(self):
        self.assertEqual(replay([row([])])[1:], (["2027-01-01"], []))
        self.assertEqual(replay([row()], day="2027-01-01")[1:], ([], []))
        self.assertTrue(replay([{"Date": "2027-01-01"}])[2])
        self.assertTrue(replay([])[2])
        with patch.object(Path, "glob", return_value=[]):
            metrics, dates, issues = ff.read_forward("2027-01-02", RULES)
            self.assertIsNone(metrics["Test0"]["be"])
            self.assertEqual((dates, issues), ([], []))


if __name__ == "__main__":
    unittest.main()
