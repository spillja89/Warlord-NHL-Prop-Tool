"""Offline official-feed tests. No public requests or file dependencies."""
import unittest
from unittest.mock import patch

import ssq_official as nhl
from ssq_grading import grade_tickets


DAY = "2026-12-18"
GAME = 2026020564
START = "2026-12-19T01:00:00Z"
LEG = dict(game_id=GAME, player_id=1, team="ANA", game="ANA@MIN", player="Example",
           market="PPP", line=0.5, start_utc=START, odds_utc="2026-12-18T18:00:00Z")


def report():
    return dict(id=GAME, gameDate=DAY, startTimeUTC=START, gameState="OFF",
                awayTeam=dict(abbrev="ANA", score=1), homeTeam=dict(abbrev="MIN", score=0))


def skater(pid, g, a):
    return dict(playerId=pid, goals=g, assists=a, points=g+a, powerPlayGoals=g, sog=g+1, toi="15:43")


class Official(unittest.TestCase):
    def setUp(self):
        self.goal = dict(teamAbbrev=dict(default="ANA"), strength="pp", eventId=3, playerId=1,
                         assists=[dict(playerId=2)])
        self.periods = [dict(periodDescriptor=dict(periodType="REG"), goals=[self.goal])]
        self.box = dict(report(), gameOutcome=dict(lastPeriodType="REG"), playerByGameStats={
            "awayTeam": dict(forwards=[skater(1,1,0)], defense=[skater(2,0,1)]),
            "homeTeam": dict(forwards=[skater(3,0,0)], defense=[]),
        })
        self.landing = dict(report(), summary=dict(scoring=self.periods))
        self.mock = patch.object(nhl, "_read", side_effect=lambda game, kind:
                                 self.box if kind == "boxscore" else self.landing)
        self.read = self.mock.start()
        self.addCleanup(self.mock.stop)

    def test_official_snapshot_is_shared_only_within_one_morning(self):
        today = nhl.morning_fetcher()
        today(DAY, GAME, [LEG])
        today(DAY, GAME, [dict(LEG, player_id=2)])
        self.assertEqual(self.read.call_count, 2)
        nhl.morning_fetcher()(DAY, GAME, [LEG])
        self.assertEqual(self.read.call_count, 4)

    def rows(self, *legs):
        return nhl.fetch_rows(DAY, GAME, list(legs or [LEG]))

    def test_power_play_goal_assist_zero_and_missing(self):
        player = lambda pid: dict(LEG, player_id=pid)
        results = self.rows(LEG, player(2), dict(player(3), team="MIN"), player(4), LEG)
        self.assertEqual([r["Grade_Status"] for r in results], ["FINAL"]*3 + ["NO_PLAYER"])
        self.assertEqual([r.get("Actual_PPP") for r in results], [1, 1, 0, None])
        self.assertEqual([r["Actual_Points"] for r in results[:3]], [1, 1, 0])
        self.assertEqual([r["Actual_SOG"] for r in results[:3]], [2, 1, 1])
        self.assertEqual(self.read.call_count, 3)

    def test_zero_and_unverifiable_ice_time_stay_pending(self):
        ticket = dict(id="one", date=DAY, category="Single", book="Test", odds=150,
                      locked_utc="2026-12-18T23:00:00Z", legs=[dict(LEG, team="MIN", player_id=3)])
        skater_data = self.box["playerByGameStats"]["homeTeam"]["forwards"][0]
        for value in ("0:00", "00:00", "00:64", "", "abc", None):
            skater_data["toi"] = value
            results = self.rows(*ticket["legs"])
            self.assertNotIn("Actual_PPP", results[0])
            self.assertEqual(grade_tickets([ticket], results)[0]["status"], "PENDING")
        del skater_data["toi"]
        self.assertEqual(grade_tickets([ticket], self.rows(*ticket["legs"]))[0]["status"], "PENDING")
        skater_data["toi"] = "00:01"
        self.assertEqual(grade_tickets([ticket], self.rows(*ticket["legs"]))[0]["status"], "LOSS")

    def test_no_accidental_shootout_goal_or_ppp(self):
        self.box["gameOutcome"]["lastPeriodType"] = "SO"
        self.box["awayTeam"]["score"] = self.landing["awayTeam"]["score"] = 2
        self.box["homeTeam"]["score"] = self.landing["homeTeam"]["score"] = 1
        self.periods.append(dict(periodDescriptor=dict(periodType="OT"), goals=[]))
        self.periods[0]["goals"].append(dict(teamAbbrev=dict(default="MIN"), strength="ev",
                                             eventId=4, playerId=3, assists=[]))
        self.periods.append(dict(periodDescriptor=dict(periodType="SO"), goals=[dict(self.goal, eventId=5)]))
        result, = self.rows()
        self.assertEqual((result["Actual_Goal"], result["Actual_PPP"]), (1, 1))

    def test_official_start_controls_settlement(self):
        ticket = dict(id="one", date=DAY, category="Single", book="Test", odds=150,
                      locked_utc="2026-12-18T23:00:00Z", legs=[dict(LEG, start_utc="2026-12-19T02:00:00Z")])
        self.assertEqual(grade_tickets([ticket], self.rows())[0]["status"], "WIN")
        self.box["startTimeUTC"] = self.landing["startTimeUTC"] = ticket["locked_utc"]
        self.assertEqual(grade_tickets([ticket], self.rows())[0]["status"], "INVALID")

    def test_no_settlement_if_live(self):
        self.box["gameState"] = "LIVE"
        self.assertEqual(self.rows(), [])
        self.assertEqual(self.read.call_count, 1)
        self.box["gameState"], self.landing["gameState"] = "FINAL", "LIVE"
        self.assertEqual(self.rows(), [])

    def test_mismatched_team_game_and_date_fail(self):
        for change in (dict(game="MIN@ANA"), dict(game_id=12), dict(team="MIN"), dict(team="EDM")):
            with self.assertRaises(ValueError):
                self.rows(dict(LEG, **change))
        self.landing["id"] = GAME+1
        with self.assertRaises(ValueError):
            self.rows()
        self.box["gameDate"] = "2026-12-19"
        with self.assertRaises(ValueError):
            self.rows()

    def test_incomplete_pp_data_cannot_grade_a_loss(self):
        helper = dict(LEG, player_id=2)
        for change in (dict(strength=""), dict(strength="ev"), dict(assists=[]), dict(assists=None)):
            with self.subTest(change=change):
                self.periods[0]["goals"] = [dict(self.goal, **change)]
                with self.assertRaises(ValueError):
                    self.rows(LEG, helper)
        self.periods[0]["goals"] = []
        with self.assertRaises(ValueError):
            self.rows(helper)
        self.landing["summary"] = {}
        with self.assertRaises(ValueError):
            self.rows(helper)


class NetworkErrors(unittest.TestCase):
    def test_network_failure_is_actionable(self):
        with patch.object(nhl, "urlopen", side_effect=TimeoutError("timed out")) as call:
            with self.assertRaisesRegex(RuntimeError, "boxscore unavailable"):
                nhl.fetch_rows(DAY, GAME, [LEG])
            self.assertEqual(call.call_args.args[0].full_url,
                             "https://api-web.nhle.com/v1/gamecenter/2026020564/boxscore")


if __name__ == "__main__":
    unittest.main()
