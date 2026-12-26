"""Offline regression checks for the December 26 prospective cohort."""
from datetime import datetime, timezone
from unittest.mock import patch
import gzip
import hashlib
import json
import unittest

import pandas as pd

import forge_live as forge
import forge_trials as trial
import pregame_archive
import freeze_daily_slate


DAY = "2026-12-26"
STAMP = pd.Timestamp("2026-12-26T20:00:00Z")
ALL = {"Ember Link", "Molten Thread", "Twin Temper", "Crucible", "Hammerfall", "Flashpoint"}


class Clock(datetime):
    @classmethod
    def now(cls, tz=None):
        return STAMP.to_pydatetime().astimezone(tz)


class TrialCohort(unittest.TestCase):
    def setUp(self):
        skaters, teams, goalies, history, games, report = [], [], [], [], [], []
        for i in range(10):
            gid = 2026020100 + i
            day = f"2026-12-{i+1:02d}"
            raw = int(day.replace("-", ""))
            games.append(dict(d=day, g=int(i == 0), a=0, s=2 if i >= 5 else 3,
                              pp=int(i == 0), toi="24:00"))
            history.append([gid, day, "STL", "DAL", [0, 2, 180], [0, 3, 360]])
            report.append(dict(playerId=8477777, gameId=gid, gameDate=day, ppGoals=int(i == 0)))
            for sit, seconds in [("all", 1440), ("5on5", 894), ("5on4", 180)]:
                skaters.append(dict(
                    playerId=8477777, gameId=gid, gameDate=raw, situation=sit, icetime=seconds,
                    OnIce_F_xGoals=0.455, I_F_goals=int(i == 0),
                    I_F_primaryAssists=0, I_F_secondaryAssists=0,
                    I_F_shotsOnGoal=2, I_F_highDangerShots=int(i >= 8),
                    I_F_shotAttempts=6 + int(i >= 5), OnIce_F_shotAttempts=6 + int(i == 0)))
            for sit, seconds in [("5on5", 3000), ("4on5", 360)]:
                teams.append(dict(team="STL", gameId=gid, gameDate=raw, situation=sit,
                                  iceTime=seconds, shotsOnGoalAgainst=30,
                                  goalsAgainst=2 + int(i < 2), xGoalsAgainst=.781,
                                  highDangerShotsAgainst=3))
            goalies.append(dict(playerId=8488888, gameId=gid, gameDate=raw,
                                situation="all", icetime=3600, goals=4, xGoals=3, ongoal=36))
        self.src = dict(skaters=pd.DataFrame(skaters), teams=pd.DataFrame(teams),
                        goalies=pd.DataFrame(goalies), official=history)
        self.report = pd.DataFrame(report)
        self.row = dict(
            Date=DAY, Player_ID=8477777, Player="Test Forward", Team="DAL", Opp="STL",
            Game_ID=2026020601, Game="DAL@STL", Opp_Team_GP=10, Opp_GP=10,
            Opp_Goalie_ID=8488888, Model_Player_GP=10, Move_Kit_Version="unit",
            StartTimeUTC="2026-12-27T01:00:00Z", Odds_Checked_UTC="2026-12-26T19:50:00Z",
            Fired_Moves="[]", Form_Log=json.dumps(dict(season="2026-27", games=games)),
            Conf_Points=80, Conf_Assists=88, BDL_Points_Line_1=1.5,
            BDL_Points_Odds_1=225, BDL_Points_Book_1="DraftKings",
            BDL_Points_Line_2=.5, BDL_Points_Odds_2=-110, BDL_Points_Book_2="BetMGM",
            BDL_Points_Line_3=.5, BDL_Points_Odds_3=150, BDL_Points_Book_3="Other",
            Odds_Selected_Books=json.dumps(["DraftKings", "BetMGM"]))
        for market in ["Points", "Assists", "SOG", "Goal", "PPP"]:
            if market != "PPP":
                self.row[f"Matrix_{market}"] = "Green"
            self.row[f"BDL_{market}_Line"] = 2.5 if market == "SOG" else .5
            self.row[f"BDL_{market}_Odds"] = -125 if market == "Points" else 175
            self.row[f"BDL_{market}_Book"] = "DraftKings"
        for mock in (patch.object(forge, "datetime", Clock), patch.object(forge, "sources", return_value=self.src),
                     patch.object(pd.Timestamp, "now", return_value=STAMP)):
            mock.start()
            self.addCleanup(mock.stop)

    def resolve(self, **changes):
        prepared = trial.features(self.src, DAY, skater_report=self.report)
        return {x[0]: x[1:] for x in trial.matches({**self.row, **changes}, prepared, DAY)}

    def capture(self, **changes):
        return forge.capture(pd.DataFrame([{**self.row, **changes}]), DAY,
                             official=self.src["official"], skater_report=self.report)

    def test_boundaries_and_allowed_exact_lines(self):
        self.assertEqual(len(forge.RULES), 8)
        self.assertTrue(ALL.isdisjoint(x[0] for x in forge.RULES))
        self.assertEqual({x[0] for x in trial.RULES}, ALL)
        found = self.resolve()
        self.assertEqual(set(found), ALL)
        self.assertEqual(found["Molten Thread"], ["Points", .5, -110, "BetMGM"])
        self.assertEqual(found["Twin Temper"], ["Points", 1.5, 225, "DraftKings"])
        self.assertEqual(set(self.resolve(Conf_Assists=87)), ALL - {"Ember Link"})
        self.assertEqual(set(self.resolve(Conf_Points=79)), ALL - {"Twin Temper"})
        self.assertEqual(set(self.resolve(Conf_Points=76)), ALL - {"Twin Temper", "Molten Thread"})
        self.assertEqual(set(self.resolve(Matrix_Points="Yellow")), ALL - {"Twin Temper", "Molten Thread"})
        self.assertEqual(set(self.resolve(Matrix_Assists="Yellow", Matrix_Goal="Red", Matrix_SOG="Red")),
                         ALL - {"Ember Link", "Crucible", "Hammerfall"})
        self.assertEqual(set(self.resolve(BDL_SOG_Line=1.5)), ALL - {"Hammerfall"})
        self.assertEqual(set(self.resolve(BDL_PPP_Odds=99)), ALL - {"Flashpoint"})

    def test_one_input_at_a_time(self):
        def misses(frame, index, field, val, profile):
            old = frame.at[index, field]
            try:
                frame.at[index, field] = val
                self.assertEqual(set(self.resolve()), ALL - {profile})
            finally:
                frame.at[index, field] = old

        # Entries are ordered all, 5v5, 5v4 for each skater game.
        sk = self.src["skaters"]
        misses(sk, 2, "OnIce_F_xGoals", .1, "Ember Link")
        misses(sk, 29, "OnIce_F_xGoals", .451, "Molten Thread")
        misses(sk, 29, "OnIce_F_shotAttempts", 5, "Flashpoint")
        misses(sk, 27, "I_F_shotAttempts", 6, "Flashpoint")
        misses(sk, 27, "I_F_highDangerShots", 0, "Crucible")
        misses(sk, 28, "icetime", 893, "Hammerfall")
        misses(self.src["goalies"], 9, "goals", 3, "Hammerfall")
        misses(self.src["teams"], 19, "xGoalsAgainst", .780, "Twin Temper")
        misses(self.src["teams"], 18, "goalsAgainst", 3, "Crucible")
        misses(self.report, 9, "ppGoals", 1, "Molten Thread")
        log = json.loads(self.row["Form_Log"])
        log["games"][-1]["s"] = 1
        self.assertEqual(set(self.resolve(Form_Log=json.dumps(log))), ALL - {"Ember Link"})
        # Lower xG/g with identical xG/60. This isolates the 1.5 threshold.
        sk.loc[sk.situation.eq("5on4"), ["icetime", "OnIce_F_xGoals"]] = [150, .4]
        self.assertEqual(set(self.resolve()), ALL - {"Twin Temper"})

    def test_missing_history_never_becomes_zero(self):
        self.assertNotIn("Hammerfall", self.resolve(Opp_GP=11))
        self.assertNotIn("Hammerfall", self.resolve(Opp_Goalie_ID=None))
        self.assertEqual(self.resolve(Form_Log=""), {})
        log = json.loads(self.row["Form_Log"])
        log["games"][-1]["d"] = DAY
        self.assertEqual(self.resolve(Form_Log=json.dumps(log)), {})
        self.report = self.report.iloc[1:]
        self.assertNotIn("Molten Thread", self.resolve())
        self.src["teams"].loc[18, "goalsAgainst"] = float("nan")
        self.assertNotIn("Crucible", self.resolve())

    def test_freeze_reload_unsettled_and_grading(self):
        initial = self.capture()
        self.assertEqual(initial.iloc[0].Fired_Moves, "[]")
        self.assertEqual(set(trial.STATUS.values()), {"Forward test", "Watch", "Parked"})
        self.assertEqual(trial.STATUS["Flashpoint"], "Parked")
        self.assertEqual(trial.STATUS["Hammerfall"], "Watch")
        self.assertEqual(trial.STATUS["Crucible"], "Watch")
        self.assertEqual(len(trial.saved(initial.iloc[0])), 6)
        self.assertEqual(len(forge.saved(initial.iloc[0])), len(forge.matches(
            self.row, forge.features(self.src, DAY), DAY)))
        frame = initial.assign(Snapshot_Built_UTC=STAMP.isoformat())
        frozen = freeze_daily_slate.freeze_rows(frame, pd.DataFrame(), STAMP.to_pydatetime())
        raw = pregame_archive.frame_bytes(pregame_archive.merge_frozen(frozen, frozen))
        restored = pregame_archive.unpack(gzip.compress(raw), hashlib.sha256(raw).hexdigest(), DAY)
        self.assertEqual(len(restored), 1)
        self.assertEqual(trial.saved(restored.iloc[0]), trial.saved(initial.iloc[0]))
        self.assertEqual(trial.returns(restored), [])
        settled = restored.assign(
            Grade_Status="FINAL", Resolved_Player_ID=self.row["Player_ID"],
            Resolved_Game_ID=self.row["Game_ID"], Actual_Assists=1, Actual_Points=1,
            Actual_SOG=3, Actual_PPP=0, Actual_Goal=0, BDL_Points_Odds_2=888)
        self.assertEqual(trial.returns(settled.assign(Grade_Status="NO_PLAYER")), [])
        out = trial.returns(pd.concat([settled, settled], ignore_index=True))
        self.assertEqual(len(out), 6)
        self.assertEqual(trial.returns(settled), out)
        by_name = {r["Move"]: r for r in out}
        self.assertEqual(by_name["Molten Thread"]["Units"], .91)
        self.assertEqual(by_name["Molten Thread"]["BE"], "52.4%")
        self.assertEqual(by_name["Twin Temper"]["Units"], -1.)
        self.assertEqual(by_name["Flashpoint"]["Units"], -1.)
        self.assertEqual(by_name["Hammerfall"]["Units"], 1.75)
        for result in out:
            self.assertIn(result["Record"], {"0/1", "1/1"})
        prior = settled.drop(columns=[k for k in settled if k.startswith("Forge_Trial")])
        self.assertEqual(forge.returns(settled), forge.returns(prior))
        self.assertEqual(trial.returns(prior), [])

    def test_no_late_prices_or_retroactive_tags(self):
        for change in [dict(StartTimeUTC=STAMP.isoformat()), dict(Odds_Checked_UTC=""),
                       dict(Odds_Checked_UTC="2026-12-26T20:01:00Z")]:
            self.assertEqual(trial.saved(self.capture(**change).iloc[0]), [])
        row = self.capture().iloc[0].to_dict()
        for change in [dict(Forge_Trial_UTC=self.row["StartTimeUTC"]),
                       dict(Forge_Trial_Version="unknown"), dict(Forge_Trial_Matches="{broken"),
                       dict(Forge_Trial_Matches='[["Ember Link","SOG",0.5,110,"BetMGM"]]')]:
            self.assertEqual(trial.saved({**row, **change}), [])


if __name__ == "__main__":
    unittest.main()
