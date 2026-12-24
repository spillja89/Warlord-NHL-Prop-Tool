import json
import unittest
from datetime import date
from unittest.mock import patch

import pandas as pd

import official_tracker_history as nhl
from official_display_history import saved_logs
from hot_players import attach_display_history, display_form_log
from tracker_integrity import check


class CoverageTests(unittest.TestCase):
    def test_partial_offer_detected_even_when_no_price_qualifies(self):
        frame = pd.DataFrame([dict(BDL_Assists_Line=.5, BDL_Assists_Book="  "),
                              dict(BDL_Assists_Line=None, BDL_Assists_Book=None)])
        info = check(frame)
        self.assertEqual(info["priced"], 0)
        self.assertIn("Assists incomplete book offers · 1", info["warnings"])

    def test_holiday_gap_preserves_last_prior_game(self):
        week = [{"date":f"2026-12-{n}", "numberOfGames":0, "games":[]} for n in (23,24,25)]
        with patch.object(nhl.gc, "_get") as get:
            get.return_value.json.return_value = {"gameWeek":week}
            history = nhl.official_games.__wrapped__(date(2026,12,26))
            self.assertEqual(len(history), 600)
            self.assertEqual(history[-1][1], "2026-12-22")

    def test_all_six_exact_lines_and_unknown_stat(self):
        row = dict(Date="2026-12-22", Player="Player", Game="A@B", Player_ID=8481234)
        for k, line in [("Points", .5), ("Assists", .5), ("ATG", .5),
                        ("PPP", .5), ("SOG", 2.5), ("Goal", .5)]:
            row.update({f"BDL_{k}_Line":line, f"BDL_{k}_Odds":110, f"BDL_{k}_Book":"Book"})
        row.update(BDL_Points_Line_1=1.5, BDL_Points_Odds_1=315, BDL_Points_Book_1="Book",
                   BDL_SOG_Line_1=1.5, BDL_SOG_Odds_1=-210, BDL_SOG_Book_1="Book")
        games = [dict(d=f"2026-12-{i:02d}", g=0, a=0, s=0, pp=0) for i in range(1,11)]
        games[-1]["pp"] = None
        row["Form_Log"] = json.dumps(dict(season="2026-27", games=games))
        frame = pd.DataFrame([row, row])
        before = frame.copy()
        info = check(frame)
        self.assertEqual([p["Priced"] for p in info["props"]], [1]*6)
        self.assertEqual([p["L10"] for p in info["props"]], [1]*5+[0])
        self.assertEqual([p["Short L20"] for p in info["props"]], [1]*5+[0])
        self.assertEqual(info["props"][-1]["Missing stats"], 1)
        pd.testing.assert_frame_equal(frame, before)

    def test_all_prior_appearances_offline(self):
        with patch("requests.sessions.Session.request", side_effect=AssertionError("network")):
            reports, _, history, _ = nhl.load_reports(None, date(2026,12,23))
            self.assertEqual(len(history), 600)
            sk = reports["skater_powerplay"]
            ids = set(sk.playerId.astype(str))
            saved = saved_logs(ids, "2026-12-23", sk)
            self.assertEqual(set(saved), ids)
            for pid, group in sk.groupby("playerId"):
                self.assertEqual([g["d"] for g in json.loads(saved[str(pid)])["games"]],
                                 sorted(group.gameDate, reverse=True))
            frame = pd.DataFrame([dict(Date="2026-12-23", Player="Example", Player_ID=min(ids),
                BDL_Goal_Line=.5, BDL_Goal_Odds=130, BDL_Goal_Book="Book", Form_Log="{}")])
            out = attach_display_history(frame, None, "2026-12-23", skater_report=sk)
            self.assertEqual(out.Form_Log.iloc[0], "{}")
            self.assertEqual(display_form_log(out.iloc[0]), saved[min(ids)])
            self.assertIsNone(display_form_log(out.assign(Date="2026-12-24").iloc[0]))
