"""Exercise the real Forge workload gate without any network calls."""
from concurrent.futures import Future
from datetime import datetime, timezone
import json
import unittest
from unittest.mock import patch

import pandas as pd
import forge_live as forge


DAY = "2026-12-21"


class Clock(datetime):
    @classmethod
    def now(cls, tz=None):
        return cls(2026, 12, 21, 20, tzinfo=timezone.utc).astimezone(tz)


class ForgeOfficialHistory(unittest.TestCase):
    def setUp(self):
        self.history = [
            [2026020000+i, f"2026-12-{i:02d}", "STL", "DAL", [0, 2, 180], [0, 2, 222]]
            for i in range(1, 11)
        ]
        self.frame = pd.DataFrame([{
            "Date": DAY, "Game_ID": 2026020586, "Player_ID": 123, "Player": "Test",
            "Team": "FLA", "Opp": "STL", "Opp_Team_GP": 10, "Matrix_Assists": "Green",
            "Conf_Assists": 90, "BDL_Assists_Line": 0.5, "BDL_Assists_Odds": -125,
            "BDL_Assists_Book": "Hard Rock Bet", "StartTimeUTC": "2026-12-22T00:00:00Z",
            "Odds_Checked_UTC": "2026-12-21T20:17:20Z",
        }])
        for patcher in [
            patch.object(forge, "_pending", {}),
            patch.object(forge, "datetime", Clock),
            patch.object(forge, "time"),
            patch.object(forge.pd.Timestamp, "now", return_value=pd.Timestamp("2026-12-21T20:17:30Z")),
        ]:
            patcher.start()
            self.addCleanup(patcher.stop)
        forge.time.time.return_value = 3600

    def source(self, kind, day, hour):
        if kind == "official":
            return self.history
        if kind == "teams":
            return pd.DataFrame([
                dict(gameId=gid, gameDate=int(d.replace("-", "")), team="STL",
                     situation=situation, iceTime=seconds, shotsOnGoalAgainst=shots,
                     goalsAgainst=0, xGoalsAgainst=0, highDangerShotsAgainst=0)
                for gid, d, *_ in self.history
                for situation, seconds, shots in [("5on5", 3600, 27), ("4on5", 600, 10)]
            ])
        return pd.DataFrame(columns=forge._COLS[kind].split())

    def test_capture_reuses_history_without_waiting_for_other_lookup(self):
        other = Future()
        forge._pending[DAY, 1] = {"official": other}
        with patch.object(forge, "_source", side_effect=self.source) as loader:
            row = forge.capture(self.frame, DAY, official=self.history).iloc[0]
            self.assertEqual({c.args[0] for c in loader.call_args_list}, set(forge._COLS))
        self.assertFalse(other.done())
        self.assertEqual(row.Forge_Sources, "goalies,official,skaters,teams")
        self.assertEqual(forge.saved(row), [["Siege Chorus", "Assists", 0.5, -125, "Hard Rock Bet"]])
        self.assertNotIn("Forge_Matches", self.frame)
        other.set_result([])
        self.assertEqual(forge.sources(DAY)["official"], [])

    def test_default_capture_uses_existing_lookup_and_workload_cut(self):
        with patch.object(forge, "_source", side_effect=self.source) as loader:
            normal = forge.capture(self.frame, DAY)
            self.assertEqual({c.args[0] for c in loader.call_args_list}, {*forge._COLS, "official"})
            same = forge.capture(self.frame, DAY, official=self.history)
            pd.testing.assert_frame_equal(normal, same)
            self.assertEqual(len(json.loads(normal.iloc[0].Forge_Matches)), 1)
            below = [*self.history[:-1], [*self.history[-1][:-1], [0, 2, 221]]]
            self.assertEqual(forge.capture(self.frame, DAY, official=below).iloc[0].Forge_Matches, "[]")

    def test_failure_logged_and_retried(self):
        def outage(kind, day, hour):
            if kind == "official":
                raise ValueError("report unavailable")
            return self.source(kind, day, hour)
        with patch.object(forge, "_source", side_effect=outage), self.assertLogs("forge_live") as messages:
            row = forge.capture(self.frame, DAY).iloc[0]
        self.assertIn("official source failed", messages.output[0])
        self.assertEqual(row.Forge_Sources, "goalies,skaters,teams")
        self.assertEqual(row.Forge_Matches, "[]")
        with patch.object(forge, "_source", side_effect=self.source):
            self.assertEqual(len(forge.saved(forge.capture(self.frame, DAY).iloc[0])), 1)

    def test_timeout_logged_and_no_claim_of_official_coverage(self):
        jobs = {kind: Future() for kind in [*forge._COLS, "official"]}
        for kind in forge._COLS:
            jobs[kind].set_result(self.source(kind, DAY, 1))
        forge._pending[DAY, 1] = jobs
        with patch.object(forge, "wait", return_value=({jobs[k] for k in forge._COLS}, {jobs["official"]})), \
                self.assertLogs("forge_live") as messages:
            self.assertNotIn("official", forge.sources(DAY))
        self.assertIn("official source timed out", messages.output[0])


if __name__ == "__main__":
    unittest.main()
