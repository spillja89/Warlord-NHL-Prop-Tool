"""The live Chosen roster follows the Chicago calendar, not the latest CSV."""
from datetime import datetime
from unittest import TestCase
from unittest.mock import Mock, patch

import battle_roster as roster
import chosen_live_ui as badges


def clock(instant):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.fromisoformat(instant).astimezone(tz)
    return Clock


class ChosenMidnight(TestCase):
    def test_old_slate_disappears_at_local_midnight(self):
        for day, before, after in (
            ("2026-12-31", "2027-01-01T05:59:59+00:00", "2027-01-01T06:00:00+00:00"),
            ("2026-06-30", "2026-07-01T04:59:59+00:00", "2026-07-01T05:00:00+00:00"),
        ):
            for owner in (True, False):
                with self.subTest(day=day, owner=owner):
                    pick = {"date": day, "pick_id": "saved", "market": "PPP"}
                    store = Mock(spec=["public_rows"])
                    store.public_rows.return_value = [pick]
                    with patch.object(roster, "datetime", clock(before)):
                        self.assertEqual(roster._rollover_ms(day), 1000)
                        self.assertEqual(roster.roster_picks(store, day, owner_access=owner), [pick])
                    with patch.object(roster, "datetime", clock(after)):
                        self.assertEqual(roster._rollover_ms(day), 0)
                        self.assertEqual(roster.roster_picks(store, day, owner_access=owner), [])
                        store.public_rows.assert_called_once_with()
                        today = roster._today()
                        self.assertEqual(roster.roster_picks(store, today, owner_access=owner), [])
                        new = {"date": today, "pick_id": "new", "market": "Goal"}
                        store.public_rows.return_value.append(new)
                        self.assertEqual(roster.roster_picks(store, today, owner_access=owner), [new])
                        self.assertEqual(store.public_rows.return_value, [pick, new])

    def test_midnight_follows_daylight_saving_transitions(self):
        for day, start, hours in (
            ("2026-03-08", "2026-03-08T06:00:00+00:00", 23),
            ("2026-11-01", "2026-11-01T05:00:00+00:00", 25),
        ):
            with patch.object(roster, "datetime", clock(start)):
                self.assertEqual(roster._rollover_ms(day), hours * 3600000)

    def test_stale_fragment_never_reads_picks_or_renders_old_cards(self):
        ui = Mock(session_state={"chosen_open_request": {"pick_id": "old"}})
        with patch.object(roster, "st", ui), patch.object(roster, "_today", return_value="2027-01-01"):
            setting = Mock()
            roster.render_battle_roster.__wrapped__("2026-12-31", {}, owner_access=True, setting=setting)
            setting.assert_not_called()
            ui.html.assert_not_called()
            self.assertNotIn("chosen_open_request", ui.session_state)

    def test_independent_badges_stop_after_midnight(self):
        ui = Mock(session_state={"chosen_live_results_test": {"old": {}}})
        with patch.object(badges, "st", ui), patch.object(badges, "fetch_bundles") as fetch, \
                patch.object(badges, "datetime", clock("2027-01-01T06:00:00+00:00")):
            badges.render_live_badges.__wrapped__([{"date": "2026-12-31", "pick_id": "old"}], "test")
            fetch.assert_not_called()
            self.assertNotIn("chosen_live_results_test", ui.session_state)
