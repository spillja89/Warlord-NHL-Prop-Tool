import json
import unittest
from unittest.mock import Mock, patch

import pandas as pd
from requests import Timeout

from hot_players import attach_display_history, display_form_log, scan, supplement_candidates
from player_form import summarize_form
from player_recent_form import recent_form


DAY = "2026-12-21"


def priced(pid=8481234, **kwargs):
    row = dict(Player="Skater", Team="UTA", Game="UTA@VAN", Date=DAY, Player_ID=pid,
               Form_Log="", BDL_Points_Line=.5, BDL_Points_Odds=-135,
               BDL_Points_Book="BetMGM", Fired_Moves="[]", Conf_SOG=None)
    return {**row, **kwargs}


def response(pid=8481234, **kwargs):
    # Include both a same-day game and a future game. Neither may enter history.
    games = [dict(gameId=2026020000+i, gameDate=f"2026-12-{i:02d}", homeRoadFlag="R",
                  goals=0, assists=int(i>=14), shots=3, powerPlayPoints=0,
                  toi="16:04") for i in range(1, 23)]
    result = Mock(status_code=200)
    result.json.return_value = dict(dict(seasonId=20262027, gameTypeId=2,
                                         playerId=pid, gameLog=games), **kwargs)
    return result


class DisplayHistoryTests(unittest.TestCase):
    def test_verified_history_survives_429_but_wrong_team_or_missing_day_does_not(self):
        from official_display_history import saved_logs
        fixture = {2026020001: [2026020001, "2026-12-18", "UTA", "VAN",
                               [[8481234, 1, 2, 3, 765]], []]}
        base = dict(gameId=2026020001, gameDate="2026-12-18", teamAbbrev="UTA",
                    opponentTeamAbbrev="VAN", homeRoad="R", gamesPlayed=1,
                    playerId=8481234, ppGoals=1, ppAssists=1, ppPoints=2)
        session = Mock()
        session.get.return_value = Mock(status_code=429)
        frame = pd.DataFrame([priced(), priced(8481235)])
        with patch("official_display_history._archive", return_value=("2026-12-20", fixture)):
            report = pd.DataFrame([base, dict(base, gameId=2026020010, gameDate=DAY)])
            saved = attach_display_history(frame, session, DAY, skater_report=report)
            session.get.assert_called_once()
            self.assertIn("8481235", session.get.call_args.args[0])
            self.assertEqual(json.loads(display_form_log(saved.iloc[0]))["games"], [
                dict(d="2026-12-18", g=1, a=2, s=3, h="R", pp=2, toi="12:45")])
            self.assertIsNone(display_form_log(saved.iloc[1]))
            for invalid in ([dict(base, gameDate="2026-12-19")], [dict(base, teamAbbrev="TOR")],
                            [base, dict(base, gameId=2026020002, gameDate="2026-12-19")]):
                self.assertEqual(saved_logs({"8481234"}, DAY, pd.DataFrame(invalid)), {})

    def test_only_missing_priced_players_and_zero_changes_to_original_columns(self):
        primary = json.dumps({"season":"2026-27", "games":[{"d":"2026-12-10","a":0}]})
        frame = pd.DataFrame([
            priced(BDL_Goal_Line=.5, BDL_Goal_Odds=250, BDL_Goal_Book="BetMGM"),
            priced(8482234, Form_Log=primary), priced(8483234, BDL_Points_Odds=None),
            priced(8484234, Date="2026-12-20"), priced(8485234, Odds_Selected_Books='["other"]')
        ])
        original = frame.copy()
        session = Mock()
        session.get.return_value = response()
        saved = attach_display_history(frame, session, DAY)
        session.get.assert_called_once()
        self.assertIn("/8481234/game-log/20262027/2", session.get.call_args.args[0])
        pd.testing.assert_frame_equal(frame, original)
        pd.testing.assert_frame_equal(saved[frame.columns], original)
        self.assertEqual(saved.Display_Form_Log.ne("").sum(), 1)
        row = saved.iloc[0].to_dict()
        log = display_form_log(row)
        self.assertEqual(len(json.loads(log)["games"]), 20)
        self.assertEqual(json.loads(log)["games"][0]["d"], "2026-12-20")
        self.assertEqual(summarize_form(log, "Points", .5)["l10"], (7, 10))
        self.assertIsNotNone(recent_form(log, "Points", .5, DAY))
        self.assertEqual(scan([row])["hot"][0]["history_source"], "Saved NHL display history")
        self.assertEqual(supplement_candidates([row]), [])
        self.assertIsNone(display_form_log(dict(row, Player_ID=8489999)))
        self.assertIsNone(display_form_log(dict(row, Date="2026-12-22")))
        self.assertEqual(display_form_log(dict(row, Form_Log=primary)), primary)
        self.assertIs(attach_display_history(saved, session, DAY), saved)
        session.get.assert_called_once()

    def test_unverified_log_never_makes_a_match(self):
        for reply in (response(8486789), response(seasonId=20252026), response(gameTypeId=3),
                      response(gameLog=[]), response(gameLog=[{}])):
            session = Mock()
            session.get.return_value = reply
            saved = attach_display_history(pd.DataFrame([priced()]), session, DAY)
            self.assertIsNone(display_form_log(saved.iloc[0]))
            self.assertEqual(len(supplement_candidates(saved.to_dict("records"))), 1)

    def test_partial_logs_do_not_create_false_hits(self):
        session = Mock()
        reply = response()
        reply.json.return_value["gameLog"][18]["goals"] = None
        session.get.return_value = reply
        saved = attach_display_history(pd.DataFrame([priced()]), session, DAY)
        result = scan(saved.to_dict("records"))
        self.assertEqual(result["pending"][0]["reason"], "Missing stat inside L10")
        self.assertFalse(result["hot"])

    def test_rate_limit_stops_queued_requests_and_deadline_skips_calls(self):
        frame = pd.DataFrame([priced(8481234+i) for i in range(10)])
        session = Mock()
        session.get.side_effect = [Timeout(), Mock(status_code=429)]
        out = attach_display_history(frame, session, DAY, max_workers=1)
        self.assertEqual(session.get.call_count, 2)
        self.assertFalse(out.Display_Form_Log.any())
        attach_display_history(frame, session, DAY, seconds=0)
        self.assertEqual(session.get.call_count, 2)
