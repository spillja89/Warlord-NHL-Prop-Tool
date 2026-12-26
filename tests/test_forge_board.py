"""Read-only Forge surfaces, pregame boundaries and split-period returns."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

import forge_board as ui


class ForgeSurface(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.now = pd.Timestamp("2026-12-26T21:00Z")
        stamp = "2026-12-26T19:59:00Z"
        games = [dict(d=f"2026-12-{i:02d}", g=0, a=i % 2, s=3, pp=1) for i in range(1, 21)]
        self.r = dict(Player="Test Player", Player_ID=8480001, Team="DAL", Date="2026-12-26",
                      Game="DAL@WPG", Game_ID=2026020621, StartTimeUTC="2026-12-27T01:00:00Z",
                      Odds_Checked_UTC="2026-12-26T19:50Z", Forge_Version=ui.core.VERSION,
                      Forge_UTC=stamp, Forge_Sources="skaters,teams,goalies,official",
                      Form_Log=json.dumps(dict(season="2026-27", games=games)),
                      Forge_Trial_UTC=stamp, Forge_Trial_Version=ui.trial.VERSION,
                      Forge_Trial_Inputs=json.dumps({"PPxGF60_0":10,"SOG_delta5":1.2}),
                      Forge_Matches=json.dumps([["Twin Spark","Assists",.5,-110,"BetMGM"],
                                                ["Siege Chorus","Assists",.5,-110,"BetMGM"]]),
                      Forge_Trial_Matches=json.dumps([[name,m,line,-110,"BetMGM"]
                                                      for name,m,line,*_ in ui.trial.RULES]))

    def make(self, rows=None, **options):
        return ui.board_html(pd.DataFrame([self.r] if rows is None else rows),
                             now=self.now, grade_dir=self.folder, **options)

    def test_one_card_identical_actions_and_priorities(self):
        frame = pd.DataFrame([self.r, self.r])
        original = frame.copy(deep=True)
        active, watch, *_ = ui.selections(frame, self.now)
        self.assertEqual((len(active), len(watch)), (3, 2))
        self.assertEqual([x[0] for x in active[0]], ["Twin Spark", "Siege Chorus", "Ember Link"])
        html = self.make(market="Assists", standalone=True)
        self.assertEqual(html.count('<article '),1)
        self.assertIn("Inspect · 3 moves", html)
        self.assertIn("BE 52.4%", html)
        self.assertIn("5/10 ",html)
        self.assertIn("10/20 ",html)
        self.assertIn("136/178",html)
        self.assertIn("53/68",html)
        self.assertIn("Nov 27–Dec 22",html)
        self.assertIn("Nov 27–Dec 18",html)
        pd.testing.assert_frame_equal(frame, original)

    def test_market_view_and_status_isolation(self):
        html = self.make(market=ui.MARKETS["Points 1.5"], compact=True)
        self.assertIn("Twin Temper",html)
        self.assertNotIn("Molten Thread",html)
        self.assertNotIn("data:image/jpeg", html)
        self.assertIn("Over 1.5 Points",html)
        self.assertIn("0/10 ",html)
        self.assertNotIn("Flashpoint", self.make())
        self.assertEqual("", self.make(market="PPP", compact=True))
        watch = self.make(market="Goal", folded=True)
        self.assertIn("0 pregame cards", watch)
        self.assertIn("Inspect · watch only (1)",watch)
        self.assertIn("Crucible",watch)
        self.assertNotIn("Hammerfall",watch)
        self.assertNotIn("Ember Link",self.make(view="Core only"))
        tests = self.make(view="Forward tests only")
        self.assertIn("Ember Link",tests)
        self.assertNotIn("Twin Spark",tests)
        self.assertNotIn("Crucible",tests)

    def test_no_bad_price_times_or_started_rows(self):
        for change in (dict(StartTimeUTC=self.now.isoformat()), dict(StartTimeUTC=None),
                       dict(Date="2026-12-25"),dict(Odds_Checked_UTC="bad"),
                       dict(Odds_Checked_UTC="2026-12-26T20:01Z"), dict(Odds_Name_Ambiguous=True),
                       dict(Lineup_Status="Not dressed"), dict(Player_ID=0), dict(Game_ID=None),
                       dict(Forge_UTC="2026-12-26T21:04Z",Forge_Trial_UTC="2026-12-26T21:04Z")):
            with self.subTest(change):
                self.assertNotIn("<article", self.make([{**self.r, **change}]))
        self.assertEqual(ui.trial._matches(dict(self.r, Odds_Name_Ambiguous=True), {}), [])

    def test_saved_price_and_absent_log(self):
        r = dict(self.r, BDL_Assists_Odds=350, Form_Log="{}", Player="<script>demo</script>",
                 Opp_Goalie="<img onerror=alert(1)>", Forge_Trial_Inputs="broken")
        html = self.make([r], market="Assists")
        self.assertIn("&lt;script&gt;demo",html)
        self.assertNotIn("<img onerror",html)
        self.assertIn("Incomplete trial inputs",html)
        self.assertIn(">-110</b>",html)
        self.assertNotIn(">+350</b>",html)
        self.assertIn("<span>L5</span><b>—</b>",html)
        self.assertIn("Awaiting grades",html)
        self.assertNotIn("0/0",html)

    def test_original_ppp_context_survives(self):
        r = dict(self.r, Forge_Matches=json.dumps([["Storm Current","PPP",.5,225,"DK"]]),
                 PP_OnIce_xG_per_game=.5, PP_OnIce_xG_L10_per_game=.6, Opp="WPG")
        with patch.object(ui.core,"_pp_display_source",return_value=({},{},{})):
            html = self.make([r], market="PPP")
        for name in ("Player on ice","Season","L20","L10","L5","L10 vs season ↑ +20.0%",
                     "DAL PP xGF/60","WPG PK xGA/60","WPG PK %","Storm Current"):
            self.assertIn(name,html)
        self.assertNotIn("Flashpoint",html)

    def test_prior_forward_results_unchanged_pending_and_failed(self):
        prior = dict(self.r, Date="2026-12-25", Forge_UTC="2026-12-25T20:00Z",
                     Odds_Checked_UTC="2026-12-25T19:50Z",StartTimeUTC="2026-12-26T01:00Z",
                     Grade_Status="FINAL", Actual_Assists=0, Resolved_Player_ID=self.r["Player_ID"])
        path = self.folder / "tracker_2026-12-25_GRADED.csv"
        pd.DataFrame([prior,prior]).to_csv(path,index=False)
        html = self.make(market="Assists")
        self.assertIn("0/1 · 0.0%",html)
        self.assertIn('-1.00u · -100.0% ROI',html)
        self.assertIn('53/68 · 77.9%',html)
        self.assertIn('fg-neg',html)
        pd.DataFrame([dict(prior,Actual_Assists=1)]).to_csv(path,index=False)
        self.assertIn("1/1 · 100.0%",self.make(market="Assists"))
        self.assertEqual([s["Record"] for s in ui.trial_results(pd.DataFrame([prior]))],["Pending"]*6)

    def test_missing_version_safe_and_no_stale_grade_overclaim(self):
        old = {k:v for k,v in self.r.items() if not k.startswith("Forge_Trial")}
        html = self.make([old],through="2026-12-22")
        self.assertIn("Open Results to sync",html)
        self.assertIn("Twin Spark",html)
        self.assertIn("Incomplete trial inputs",html)
        self.assertNotIn("fg-trial\">",html)
        self.assertIn("No pregame cards", self.make([]))

