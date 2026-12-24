"""Tracker continuity, pregame cutoffs and component failure isolation."""
from datetime import date
import unittest
from unittest.mock import Mock, patch

import pandas as pd

import official_tracker_history as nhl
from points_context import attach_points_context
from pp_pk_windows import columns
from tracker_integrity import check, validate_capture

DAY = date(2026, 12, 21)


class OfficialHistoryTests(unittest.TestCase):
    def test_prior_game_replay_and_exact_windows(self):
        with patch("requests.sessions.Session.request", side_effect=AssertionError("network")):
            rep, codes, hist, source = nhl.load_reports(None, DAY)
        self.assertEqual(source, nhl.SOURCE)
        self.assertEqual(len(hist), 584)
        self.assertEqual(len(codes), 32)
        self.assertEqual(len(rep["skater_powerplay"]), 21023)
        self.assertTrue(all(v.gameDate.max() < DAY.isoformat() for v in rep.values()))
        self.assertEqual(len(nhl.official_games(date(2026, 12, 20))), 575)
        opp = nhl.opportunities(rep, codes, DAY).set_index("Team")
        frame = pd.DataFrame([dict(Date=DAY.isoformat(), Player_ID=8479410, Player="Mikhail Sergachev",
                                    Game="UTA@VAN", Team="UTA", Opp="VAN", Form_Log="",
                                    Model_Stats_Season="2026-2027", Team_Stats_Season="2026-2027",
                                    Team_PPO_PG=opp.loc["UTA", "Team_PPO_PG"],
                                    Team_PP_Time_PG=opp.loc["UTA", "Team_PP_Time_PG"],
                                    Opp_PK_Time_PG=opp.loc["VAN", "Team_PK_Time_PG"],
                                    Opp_PKO_PG=opp.loc["VAN", "Team_PKO_PG"],
                                    Opp_PKO_GP=opp.loc["VAN", "Team_PKO_GP"],
                                    Forge_Sources="teams,goalies,official,skaters")])
        ready = attach_points_context(frame, before_day=DAY, reports=rep, codes=codes)
        pk = columns(ready.iloc[0])
        for period, kills, total in [("L5", 6, 10), ("L10", 12, 22), ("season", 66, 113)]:
            self.assertAlmostEqual(pk[f"Opp PK {period} %"], 100*kills/total)
        self.assertEqual(check(ready)["warnings"], [])
        self.assertEqual(check(ready)["team_rows"], 1)
        missing = check(frame.drop(columns=["Forge_Sources"]))
        self.assertGreaterEqual(len(missing["warnings"]), 3)
        self.assertEqual(missing["team_rows"], 0)
        self.assertIn("official", missing["warnings"][-1])
        self.assertEqual(check(pd.concat([ready, ready], ignore_index=True).assign(Game_ID=1))["warnings"],
                         ["1 duplicate player-game rows."])

    def test_bad_official_values_rejected(self):
        row = nhl.official_games(DAY)[0]
        for bad in ([row, row], [[*row[:1], DAY.isoformat(), *row[2:]]],
                    [[*row[:4], [9, 1, 16], row[5]]],
                    [[row[0], row[1], row[3], row[2], *row[4:]]]):
            with self.assertRaises(ValueError):
                nhl.team_reports(bad, DAY)

    def test_protects_snapshot_after_merge_without_requiring_prices_or_matches(self):
        row = dict(Date=DAY.isoformat(), NHL_Team_Prior_GP=35, NHL_Opp_Prior_GP=36,
                   NHL_Team_Latest_source_date="2026-12-18", NHL_Opp_Latest_source_date="2026-12-19",
                   Team_PPO_PG=3.0, Opp_PKO_PG=2.7, Team_PP_Time_PG=4.5, Opp_PK_Time_PG=4.7)
        frame = pd.DataFrame([row])
        with patch("builtins.print"):
            self.assertEqual(validate_capture(frame)["expected"], 1)
            for bad in (frame.drop(columns="Team_PPO_PG"),
                        frame.assign(NHL_Opp_Latest_source_date=DAY.isoformat()),
                        frame.assign(Date="invalid")):
                with self.assertRaisesRegex(RuntimeError, "Previous tracker preserved"):
                    validate_capture(bad)

    def test_player_failure_preserves_team_rows(self):
        with patch("official_skater_history.skater_report", side_effect=ValueError("incomplete")):
            reports, _, history, _ = nhl.load_reports(None, DAY)
        self.assertEqual(len(reports["penaltykill"]), len(history)*2)
        self.assertNotIn("skater_powerplay", reports)

    def test_bad_archive_and_double_outage_do_not_create_blank_captures(self):
        archive = nhl.gc._archive()
        prior = [g for g in archive["games"] if g[1] < DAY.isoformat()]
        with patch.object(nhl.gc, "_archive", return_value=dict(archive, games=prior[:-1])):
            with self.assertRaises(ValueError):
                nhl.official_games.__wrapped__(DAY)
        with patch.object(nhl, "official_games", side_effect=ValueError("test")), \
             patch("points_context.fetch_reports", return_value=({}, {})):
            with self.assertRaisesRegex(RuntimeError, "last tracker"):
                nhl.load_reports(None, DAY)

    def test_secondary_reports_reject_mismatched_coverage(self):
        rep, codes = nhl.team_reports(nhl.official_games(DAY), DAY)
        with patch.object(nhl, "official_games", side_effect=ValueError("test")), \
             patch("points_context.fetch_reports", return_value=(rep, codes)):
            self.assertEqual(nhl.load_reports(None, DAY)[3], "NHL Stats")
            rep["powerplay"] = rep["powerplay"].iloc[2:]
            with self.assertRaisesRegex(RuntimeError, "last tracker"):
                nhl.load_reports(None, DAY)

    def test_schedule_missing_day_and_unfinished_rejected(self):
        for schedule in [[], [{"date": "2026-12-21", "numberOfGames": 2, "games": []}],
                         [{"date": "2026-12-21", "numberOfGames": 1, "games": [
                             {"season": 20262027, "gameType": 2, "id": 2026020585, "gameState": "LIVE"}]}]]:
            with patch.object(nhl.gc, "_get", return_value=Mock(json=lambda: {"gameWeek": schedule})):
                with self.assertRaises(ValueError):
                    list(nhl._scheduled(DAY, date(2026, 12, 22)))

    def test_extension_uses_only_prior_final_ignores_shootout_decider(self):
        gid = 2026020585
        fixture = dict(id=gid, season=20262027, gameType=2, gameState="OFF", gameDate="2026-12-21",
                       awayTeam={"abbrev": "WSH", "score": 2, "sog": 26},
                       homeTeam={"abbrev": "TOR", "score": 3, "sog": 34},
                       gameOutcome={"lastPeriodType": "SO"})
        week = [{"date": d, "numberOfGames": 1, "games": [fixture]} for d in ["2026-12-21","2026-12-22"]]
        with patch.object(nhl.gc, "_get", return_value=Mock(json=lambda: {"gameWeek": week})), \
             patch.object(nhl, "boxscore", return_value=fixture), \
             patch.object(nhl.gc, "_game", return_value=((0, 2, 240), (1, 2, 155))):
            new = list(nhl._scheduled(DAY, date(2026, 12, 22)))
            self.assertEqual(new, [[gid, "2026-12-21", "WSH", "TOR"]])
            game = nhl._extension(new[0])
            # This synthetic shootout must use the fixture, even after the
            # corresponding real game has entered the summary archive.
            with patch.object(nhl, "_summaries", return_value={}):
                rep, _ = nhl.team_reports([game], date(2026, 12, 22))
            self.assertEqual(list(rep["summary"].goalsFor), [2,2])
            self.assertEqual(list(rep["summary"].points), [1,2])
            self.assertEqual(list(rep["penaltykill"].ppGoalsAgainst), [1,0])
            self.assertEqual(list(rep["penaltykill"].pkTimeOnIcePerGame), [155,240])
            self.assertEqual(list(rep["powerplay"].homeRoad), ["R","H"])
            with self.assertRaises(ValueError):
                nhl._extension([gid, "2026-12-21", "WSH", "LAK"])


if __name__ == "__main__":
    unittest.main()
