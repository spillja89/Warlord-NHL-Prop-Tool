"""Offline checks for the SSQ scorecard of unpriced three-leg tickets."""
from copy import deepcopy
from datetime import datetime, timedelta
import unittest

from ssq_reports import combo_record
from test_ssq_reports import fixture, finals
from test_ssq_store import DAY, PUBLISHED


def settled():
    doc = fixture()
    games = {}
    for ticket in doc["tickets"]:
        leg, = ticket["legs"]
        gid = leg["game_id"]
        row, = finals(DAY, gid, [leg])
        row["Actual_Assists"] = 1
        games.setdefault(str(gid), []).append(row)
    return dict(lock=doc, games=games, published_utc=PUBLISHED,
                outcomes={"Parlay": "Hit", "SGP": "Hit", "SGP+": "Hit"},
                props={t["id"]: "WIN" for t in doc["tickets"]})


def tomorrow():
    def bump(timestamp):
        instant = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        return (instant + timedelta(days=1)).isoformat().replace("+00:00", "Z")

    doc = fixture()
    doc["locked_utc"] = bump(doc["locked_utc"])
    doc["date"] = doc["locked_utc"][:10]
    for t in doc["tickets"]:
        t.update(date=doc["date"], locked_utc=doc["locked_utc"])
        leg, = t["legs"]
        leg.update(odds_utc=bump(leg["odds_utc"]), start_utc=bump(leg["start_utc"]),
                   game_id=leg["game_id"] + 10)
    return doc


class ComboRecord(unittest.TestCase):
    def test_three_winners_count_once_and_today_stays_pending(self):
        future = tomorrow()
        docs = {DAY: fixture(), future["date"]: future}
        saved = {DAY: settled()}
        original = deepcopy((docs, saved))
        record = combo_record(docs, saved)
        prior = record["days"][DAY]
        self.assertEqual(prior["outcomes"], saved[DAY]["outcomes"])
        self.assertEqual(prior["totals"]["Overall"]["wins"], 3)
        self.assertEqual(prior["totals"]["Overall"]["pending"], 0)
        self.assertEqual(len(prior["refs"]), 5)
        today = record["days"][future["date"]]["totals"]["Overall"]
        self.assertEqual(today["pending"], 3)
        self.assertIsNone(today["hit_pct"])
        for kind in ("Parlay", "SGP", "SGP+", "Overall"):
            t = record["totals"][kind]
            n = 3 if kind == "Overall" else 1
            self.assertEqual((t["wins"], t["losses"], t["pending"], t["review"]), (n, 0, n, 0))
            self.assertEqual(t["hit_pct"], 100)
            self.assertTrue({"units", "roi_pct", "be_pct"}.isdisjoint(t))
        self.assertEqual(combo_record(docs, saved), record)
        self.assertEqual((docs, saved), original)

    def test_saved_only_replays_one_loss_and_two_wins(self):
        entry = settled()
        # Player 125 belongs only to the same-game ticket.
        entry["games"]["2026020559"][2]["Actual_Assists"] = 0
        entry["outcomes"]["SGP"] = "Miss"
        entry["props"]["2"] = "LOSS"
        totals = combo_record({}, {DAY: entry})["totals"]
        self.assertEqual(totals["SGP"]["losses"], 1)
        self.assertEqual(totals["SGP"]["hit_pct"], 0)
        self.assertAlmostEqual(totals["Overall"]["hit_pct"], 200 / 3)

    def test_void_and_unverified_excluded_from_decisions(self):
        entry = settled()
        entry["games"]["2026020559"][2]["Grade_Status"] = "VOID"
        entry["games"]["2026020561"][0]["Grade_Status"] = "NO_PLAYER"
        entry["props"].update({"2": "VOID", "4": "PENDING"})
        entry["outcomes"].update({"SGP": "Review", "Parlay": "Pending"})
        totals = combo_record({}, {DAY: entry})["totals"]
        self.assertEqual(totals["SGP"]["review"], 1)
        self.assertEqual(totals["Parlay"]["pending"], 1)
        self.assertEqual(totals["Overall"]["wins"], 1)
        self.assertEqual(totals["Overall"]["losses"], 0)
        self.assertEqual(totals["Overall"]["hit_pct"], 100)

    def test_reject_disagreement_with_published_lock_or_cached_grade(self):
        changed = fixture()
        changed["tickets"][0]["odds"] = 200
        with self.assertRaises(ValueError):
            combo_record({DAY: changed}, {DAY: settled()})
        stale = settled()
        stale["outcomes"]["SGP+"] = "Miss"
        with self.assertRaises(ValueError):
            combo_record({}, {DAY: stale})

    def test_reject_two_distinct_tickets_with_same_kind(self):
        doc = fixture()
        doc["combos"].append(dict(kind="Parlay", refs=list("134")))
        with self.assertRaises(ValueError):
            combo_record({DAY: doc}, {})
