"""Offline tests with artificial freezes, never live picks."""
import copy
import unittest

from ssq_grading import grade_tickets, summarize, validate_ticket


def leg(market="Goal", line=0.5, **fields):
    values = dict(player_id=8478421, game_id=2026020564, player="Test A", game="ANA@MIN",
                  market=market, line=line, start_utc="2026-12-19T01:00:00Z",
                  odds_utc="2026-12-18T18:30:00Z")
    return dict(values, **fields)


def ticket(key="one", odds=135, category="Single", **fields):
    values = dict(id=key, date="2026-12-18", category=category,
                  locked_utc="2026-12-18T12:31:00-06:00", book="Example", odds=odds, legs=[leg()])
    return dict(values, **fields)


def final(**fields):
    data = dict(Date="2026-12-18", Game_ID="2026020564", Player_ID="8478421",
                Resolved_Game_ID="2026020564", Resolved_Player_ID="8478421.0",
                Grade_Status="FINAL", StartTimeUTC="2026-12-19T01:00:00Z",
                Actual_Goal="1.0", Actual_Assists="1.0", Actual_Points="2",
                Actual_PPP="0", Actual_SOG=4, Outcome_Points="L")
    return dict(data, **fields)


class Grading(unittest.TestCase):
    def test_supported_props_actual_stats_only(self):
        cases = [("Goal", 0.5, "WIN"), ("Assists", 0.5, "WIN"), ("Points", 0.5, "WIN"),
                 ("Points", 1.5, "WIN"), ("PPP", 0.5, "LOSS"), ("SOG", 2.5, "WIN"),
                 ("SOG", 3.5, "WIN"), ("SOG", 4.5, "LOSS"), ("Assists", 1.5, "LOSS")]
        for market, line, outcome in cases:
            with self.subTest(market=market, line=line):
                t = ticket(legs=[leg(market, line)])
                result, = grade_tickets([t], [final()])
                self.assertEqual(result["status"], outcome)
                self.assertEqual(result["leg_results"][0]["status"], outcome)
                self.assertEqual(result["units"], 1.35 if outcome == "WIN" else -1.0)

    def test_pregame_enforcement(self):
        self.assertIsNone(validate_ticket(ticket(locked_utc="2026-12-18T18:30:00Z")))
        bad = [ticket(locked_utc="2026-12-19T01:00:00Z"),
               ticket(locked_utc="2026-12-18T18:29:59Z"),
               ticket(locked_utc="2026-12-18T19:00:00"),
               ticket(category="Parlay", legs=[leg(), leg("PPP", start_utc="2026-12-18T18:30:00Z")]),
               ticket(odds=0), ticket(odds=None), ticket(odds=float("inf")),
               ticket(book=""), ticket(legs=[]), ticket(legs=[leg("PPP", 1)]),
               ticket(legs=[leg("Unknown")]), ticket(legs=[leg(side="under")]),
               ticket(legs=[leg(player_id=None)]), ticket(legs=[leg(), leg()]),
               ticket(category="Parlay", legs=[leg(), leg()]), ticket(category="Parlay")]
        for t in bad:
            with self.subTest(t=t):
                self.assertTrue(validate_ticket(t))
                self.assertEqual(grade_tickets([t], [final()])[0]["status"], "INVALID")
        self.assertEqual(grade_tickets([ticket()], [final(StartTimeUTC="2026-12-18T18:31:00Z")])[0]["status"], "INVALID")

    def test_exact_identity_unresolved_missing_and_conflicting(self):
        for rows in ([], [final(Player_ID="1")], [final(Resolved_Player_ID="1")],
                     [final(Resolved_Game_ID="1")], [final(Game_ID="1")], [final(Date="2026-12-19")],
                     [final(Grade_Status="NO_PLAYER")], [final(Grade_Status="LIVE")],
                     [final(Actual_Goal="")], [final(Actual_Goal="nan")], [final(Actual_Goal=-1)],
                     [final(Actual_Goal=1.2)], [final(), final(Actual_Goal=0)]):
            with self.subTest(rows=rows):
                result, = grade_tickets([ticket()], rows)
                self.assertEqual((result["status"], result["units"]), ("PENDING", None))

    def test_idempotent_and_read_only(self):
        tickets, rows = [ticket(), ticket()], [final(), final()]
        before = copy.deepcopy((tickets, rows))
        result = grade_tickets(tickets, rows)
        self.assertEqual(result, grade_tickets(tickets, rows))
        self.assertEqual((tickets, rows), before)
        self.assertEqual(len(result), 1)
        self.assertEqual(summarize(result), summarize(result+result))
        self.assertEqual(summarize(result)[-1]["units"], 1.35)
        changed = ticket(odds=150)
        self.assertEqual(grade_tickets([ticket(), changed], rows)[0]["status"], "INVALID")

    def test_multi_leg_exact_ticket_price_and_void_policy(self):
        t = ticket(category="Parlay", odds=455, legs=[leg(), leg("Points", 1.5, game_id=2026020565, player_id=2)])
        first = final()
        second = final(Game_ID=2026020565, Resolved_Game_ID=2026020565, Player_ID=2, Resolved_Player_ID=2)
        for a, b, status, units in [
            (first, second, "WIN", 4.55),
            (first, dict(second, Actual_Points=1), "LOSS", -1),
            (first, dict(second, Grade_Status="NO_PLAYER"), "PENDING", None),
            (first, dict(second, Grade_Status="VOID"), "PENDING", None),
            (dict(first, Grade_Status="VOID"), dict(second, Grade_Status="VOID"), "VOID", 0.0),
        ]:
            result, = grade_tickets([t], [a,b])
            self.assertEqual((result["status"], result["units"]), (status, units))
            self.assertAlmostEqual(result["be_pct"], 100/5.55)
            self.assertEqual(summarize([result])[-1]["bets"], int(status in ("WIN","LOSS")))

    def test_summary_by_category_including_unsettled(self):
        tickets = [ticket(odds=-200), ticket("loss", odds=300, category="Longshot", legs=[leg("PPP")]),
                   ticket("pending", legs=[leg(player_id=2)]), ticket("invalid", odds=14),
                   ticket("void", legs=[leg(player_id=3)])]
        graded = grade_tickets(tickets, [final(), final(Player_ID="3", Grade_Status="VOID")])
        single, longshot, parlay, overall = summarize(graded)
        self.assertEqual([single["units"], longshot["units"], parlay["units"]], [0.5, -1.0, 0.0])
        for k in ("hit_pct", "be_pct", "roi_pct"):
            self.assertIsNone(parlay[k])
        self.assertEqual(overall["bets"], 2)
        self.assertEqual(overall["wins"], 1)
        self.assertEqual(overall["hit_pct"], 50)
        self.assertEqual(overall["units"], -0.5)
        self.assertEqual(overall["roi_pct"], -25)
        self.assertAlmostEqual(overall["be_pct"], (100/1.5 + 25)/2)
        self.assertEqual([overall[k] for k in ("pending", "void", "invalid")], [1, 1, 1])


if __name__ == "__main__":
    unittest.main()
