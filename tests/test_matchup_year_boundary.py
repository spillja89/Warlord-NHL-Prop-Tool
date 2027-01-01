"""January 1 stays in the 2026–27 season and excludes all same-day games."""
from datetime import date
import unittest
from unittest.mock import Mock, patch

import requests

import official_tracker_history as nhl
import pp_gamecenter_recovery as gc
from pp_matchup_recovery import official_context


JAN1 = date(2027, 1, 1)


class NewYearHistory(unittest.TestCase):
    def test_jan1_does_not_depend_on_either_service(self):
        with patch("requests.Session.request", side_effect=AssertionError("unexpected network")) as net:
            reports, codes, games, source = nhl.load_reports(None, JAN1)
            self.assertEqual(source, nhl.SOURCE)
            self.assertEqual(len(games), 649)
            self.assertEqual([r[0] for r in games if r[1] == "2026-12-31"],
                             list(range(2026020642, 2026020650)))
            self.assertEqual(len(nhl.official_games(date(2026,12,31))), 641)
            self.assertEqual(len(reports["skater_powerplay"]), 23363)
            for data in reports.values():
                self.assertEqual(data.gameId.nunique(), 649)
                self.assertTrue(data.gameDate.lt("2027-01-01").all())
            stats = official_context(JAN1.isoformat(), reports, codes)
            self.assertEqual(len(stats), 32)
            for team in stats.values():
                for window in ("L5", "L10", "season"):
                    self.assertTrue(0 <= team[f"Opp PK {window} %"] <= 100)
            net.assert_not_called()

    def test_equal_gaps_in_all_backup_reports_still_fail(self):
        reports, codes = nhl.team_reports(nhl.official_games(JAN1)[:-1], JAN1)
        with patch.object(nhl, "official_games", side_effect=requests.Timeout()), \
             patch("points_context.fetch_reports", return_value=(reports, codes)), \
             self.assertRaisesRegex(RuntimeError, "last tracker"):
            nhl.load_reports(None, JAN1)

    def test_load_next_day_keeps_the_season_and_stops_at_midnight(self):
        game = dict(id=2026020650, season=20262027, gameState="OFF", gameType=2,
                    awayTeam=dict(abbrev="FLA"), homeTeam=dict(abbrev="NSH"))
        week = [dict(date="2027-01-01", numberOfGames=1, games=[game]),
                dict(date="2027-01-02", numberOfGames=1, games=[dict(game, gameState="FUT")])]
        with patch.object(gc, "_get", return_value=Mock(json=lambda: {"gameWeek":week})):
            self.assertEqual(list(nhl._scheduled(JAN1, date(2027,1,2))),
                             [[2026020650,"2027-01-01","FLA","NSH"]])

    def test_final_landing_can_recover_team_summary_only(self):
        gid = 2026020650
        page = dict(id=gid, gameDate="2027-01-01", season=20262027,
                    gameState="OFF", gameType=2, periodDescriptor=dict(periodType="SO"),
                    awayTeam=dict(abbrev="FLA", score=2, sog=20),
                    homeTeam=dict(abbrev="NSH", score=3, sog=32))
        self.addCleanup(nhl._team_summary.cache_clear)
        with patch.object(nhl, "boxscore", side_effect=requests.Timeout()), \
             patch.object(gc, "_get", return_value=Mock(json=lambda:page)), \
             patch.object(gc, "_game", return_value=((0,1,120),(1,1,80))):
            for bad in [dict(gameState="LIVE"),dict(season=20272028),dict(id=gid+1),
                        dict(limitedScoring=True),dict(gameType=1)]:
                with patch.dict(page, bad), self.assertRaises(ValueError):
                    nhl._team_summary(gid)
            row = nhl._extension([gid,"2027-01-01","FLA","NSH"])
            reports, _ = nhl.team_reports([row], date(2027,1,2))
            self.assertEqual(list(reports["summary"].goalsFor), [2,2])
            self.assertEqual(list(reports["summary"].points), [1,2])
            with self.assertRaises(ValueError):
                nhl._extension([gid,"2027-01-01","NSH","FLA"])

    def test_bad_game_id_cannot_be_repaired_by_another_source_silently(self):
        with patch.object(nhl, "boxscore", side_effect=ValueError("wrong id")), \
             patch.object(gc, "_get") as get, self.assertRaises(ValueError):
            nhl._team_summary.__wrapped__(2026020650)
        get.assert_not_called()

    def test_wrong_game_summary_rejected(self):
        with patch.object(gc, "_get", return_value=Mock(content=b"<td>Game 0651</td>")), \
             self.assertRaisesRegex(ValueError, "Wrong NHL game summary"):
            gc._game.__wrapped__(2026020650, 20262027)

    def test_partial_outage_is_bounded_and_diagnostic(self):
        for status, retried in [(503, True),(429,True),(400,False),(404,False)]:
            bad = requests.Response()
            bad.status_code = status
            with patch.object(gc.requests, "get", side_effect=[bad,Mock()]) as get, \
                 patch.object(gc.time,"sleep"):
                if retried:
                    gc._get("https://example.invalid")
                else:
                    with self.assertRaises(requests.HTTPError):
                        gc._get("https://example.invalid")
                self.assertEqual(get.call_count, 1+int(retried))
        with patch.object(gc.requests, "get", side_effect=requests.Timeout()) as get, \
             patch.object(gc.time,"sleep"), self.assertRaises(requests.Timeout):
            gc._get("https://example.invalid")
        self.assertEqual(get.call_count,2)
        with patch.object(nhl, "official_games", side_effect=requests.Timeout()), \
             patch("points_context.fetch_reports", side_effect=requests.HTTPError(response=bad)), \
             self.assertRaisesRegex(RuntimeError, r"2027-01-01.*Timeout.*HTTP 404.*last tracker"):
            nhl.load_reports(None, JAN1)

