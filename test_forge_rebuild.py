"""Pregame, archive, rendering and later grading regression tests."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from unittest import TestCase
from unittest.mock import Mock

import pandas as pd
from freeze_daily_slate import freeze_rows
import forge_rebuild as h

NOW = datetime(2027, 1, 1, 22, tzinfo=timezone.utc)
DAY = "2027-01-01"


def player(**updates):
    record = dict(Date=DAY, Game="MTL@TBL", Game_ID="2026020700", Player="Example <player>",
                  Player_ID="8477777", Team="MTL", Opp="TBL", Model_Stats_Season="2026-2027",
                  StartTimeUTC="2027-01-02T00:00:00Z", Odds_Checked_UTC="2027-01-01T21:55:00Z",
                  Opp_GP=5, Opp_GAA=3.5, PP_OnIce_xG_per_game=.40,
                  PP_TOI_per_game=3.5, opp_5v5_HDCA60=1.5, Opp_Goalie_Status="Unconfirmed",
                  BDL_Assists_Line=.5, BDL_Assists_Odds=-200, BDL_Assists_Book="A",
                  BDL_PPP_Line=.5, BDL_PPP_Odds=200, BDL_PPP_Book="B",
                  Fired_Moves="[]", Move_Kit_Version="existing", Forge_Matches="[]")
    return {**record, **updates}


def names(**kwargs):
    return [x[0] for x in h.matches(player(**kwargs), DAY, NOW)]


def panel(f, **options):
    app = Mock()
    opts = dict(market=None, view="All matches", status={}, fetch=None, now=NOW)
    h.render(app, f, **{**opts, **options})
    return app.html.call_args.args[0] if app.html.called else ""


class RebuildTests(TestCase):
    def test_thresholds_and_ranges(self):
        self.assertEqual(names(), ["Arc Weaver", "Furnace Break"])
        self.assertEqual(names(BDL_Assists_Odds=140, BDL_PPP_Odds=400), names())
        self.assertEqual(names(BDL_Assists_Odds=141, BDL_PPP_Odds=401), [])
        self.assertEqual(names(BDL_Assists_Odds=-201, BDL_PPP_Odds=199), [])
        self.assertEqual(names(BDL_Assists_Line=1.5, BDL_PPP_Book=""), [])
        self.assertEqual(names(PP_TOI_per_game=3.499, Opp_GP=4), [])
        self.assertEqual(names(opp_5v5_HDCA60=1.499, Opp_GAA=3.499), [])
        self.assertEqual(names(opp_5v5_HDCA60=50, PP_OnIce_xG_per_game=.3999), [])
        self.assertEqual(names(opp_5v5_HDCA60=None, Opp_GAA=float("nan")), [])
        self.assertEqual(names(Goalie_Check_UTC="2027-01-01T23:50:00Z"), ["Arc Weaver"])

    def test_best_actual_price_and_selected_books(self):
        opts = dict(BDL_Assists_Line_1=.5, BDL_Assists_Odds_1=155, BDL_Assists_Book_1="C")
        self.assertEqual(names(**opts), ["Furnace Break"])
        self.assertEqual(names(**opts, Odds_Selected_Books='["A"]'), ["Arc Weaver"])

    def test_reject_timing_and_ambiguity(self):
        for k, v in dict(Date="2027-01-02", Game_ID=None, Player_ID=None, Model_Stats_Season="2025-2026",
                         StartTimeUTC=NOW.isoformat(), Odds_Checked_UTC="2027-01-01T23:01:00Z",
                         Lineup_Status="Not dressed", Odds_Name_Ambiguous=True, Opp="BOS").items():
            self.assertEqual(names(**{k:v}), [], k)

    def test_no_backfill_or_recalculation(self):
        f = pd.DataFrame([player()])
        self.assertIs(h.capture(f, "2026-12-31", NOW.replace(year=2026,month=12,day=31)), f)
        self.assertIs(h.capture(f, DAY, NOW.replace(day=2)), f)
        self.assertNotIn("Example", panel(f))
        out = h.capture(f, DAY, NOW)
        pd.testing.assert_frame_equal(out[f.columns], f)
        self.assertEqual(len(json.loads(out.H2_Matches.iloc[0])), 2)
        self.assertNotIn("Example", panel(out.assign(H2_Matches="[]")))
        self.assertNotIn("Example", panel(out.assign(H2_Matches="invalid")))
        self.assertNotIn("Example", panel(out.assign(H2_Version="old")))
        self.assertNotIn("Example", panel(out, now=NOW.replace(day=2,hour=0)))
        self.assertIn("Example &lt;player&gt;", panel(out))
        self.assertIn("Starter changed", panel(out, changes={"TBL"}))
        self.assertIn("Unconfirmed", panel(out))
        self.assertNotIn("Furnace Break", panel(out, market=("Assists", .5)))
        self.assertEqual(panel(out, market=("Points", 1.5)), "")
        self.assertEqual(panel(out, view="Core only"), "")

    def test_freeze_csv_and_forward(self):
        out = h.capture(pd.DataFrame([player()]), DAY, NOW)
        frozen = freeze_rows(out, pd.DataFrame(), NOW.replace(minute=5))
        self.assertEqual(frozen.H2_Matches.iloc[0], out.H2_Matches.iloc[0])
        graded = frozen.assign(Resolved_Player_ID=8477777, Resolved_Game_ID=2026020700,
                               Grade_Status="FINAL", Actual_Assists=1, Actual_PPP=0)
        raw = graded.to_csv(index=False).encode()
        fetch = Mock(return_value=raw)
        digest = sha256(raw).hexdigest()
        m,d,errors = h.read_forward("2027-01-02",h.RULES,manifest={DAY:digest},fetch=fetch)
        self.assertEqual((d,errors), ([DAY],[]))
        self.assertEqual(m["Arc Weaver"]["units"],.5)
        self.assertEqual(m["Furnace Break"]["units"],-1.)
        m,d,errors = h.read_forward("2027-01-02",h.RULES,manifest={DAY:"a"*64},fetch=fetch)
        self.assertFalse(d)
        self.assertTrue(errors)
        self.assertEqual(m["Arc Weaver"]["n"],0)
