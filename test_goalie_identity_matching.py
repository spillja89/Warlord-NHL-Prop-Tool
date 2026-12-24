import unittest
from unittest.mock import Mock

import pandas as pd

from goalie_identity import canonical_stats_name, fetch_goalie_name_ids, goalie_ids_from_rows
from nhl_edge import normalize_goalies, resolve_goalie_for_team


class GoalieIdentityTests(unittest.TestCase):
    def setUp(self):
        self.raw = pd.DataFrame([dict(
            playerId=8482447, name="Leevi Merilinen", team="VAN", situation="all",
            games_played=14, icetime=45444, ongoal=386, goals=43, xGoals=40.71,
        )])
        self.goalies = normalize_goalies(self.raw)

    def test_verified_id_repairs_provider_spelling(self):
        row = resolve_goalie_for_team(self.goalies, {}, "VAN", "Leevi Merilainen")
        self.assertEqual(row["Goalie_ID"], 8482447)
        self.assertEqual(row["GP"], 14)
        self.assertAlmostEqual(row["SV"], 343 / 386)
        self.assertAlmostEqual(row["GAA"], 43 * 3600 / 45444)
        self.assertEqual(row["xGA"], 40.71)
        self.assertEqual(row["Match_Method"], "nhl_player_id")
        self.assertEqual(row["Stats_Name"], "Leevi Merilainen")

    def test_only_the_known_alias_with_both_verified_ids_is_repaired(self):
        args = ["Leevi Meriläinen", "Leevi Merilinen", "8482447", 8482447.0, "nhl_player_id"]
        self.assertEqual(canonical_stats_name(*args), args[0])
        for index, value in [(0, "Other Goalie"), (1, "Leevi Merln"), (2, None),
                             (2, 8482447.5), (3, 8482448), (4, "exact_name")]:
            bad = args.copy()
            bad[index] = value
            self.assertEqual(canonical_stats_name(*bad), bad[1])

    def test_wrong_team_or_explicit_id_cannot_borrow_stats(self):
        self.assertIsNone(resolve_goalie_for_team(
            self.goalies, {}, "STL", "Leevi Merilainen")["GP"])
        self.assertIsNone(resolve_goalie_for_team(
            self.goalies, {}, "VAN", "Leevi Merilainen", starter_id=1)["GP"])

    def test_official_lineup_id_handles_abbreviated_name(self):
        row = resolve_goalie_for_team(
            self.goalies, {}, "VAN", "L. Merilainen", starter_id=8482447)
        self.assertEqual(row["Goalie_ID"], 8482447)

    def test_feed_outage_retains_verified_identity(self):
        session = Mock()
        session.get.side_effect = TimeoutError("unavailable")
        self.assertEqual(fetch_goalie_name_ids(session, 2026)["leevimerilainen"], 8482447)

    def test_duplicate_official_names_are_not_guessed(self):
        self.assertEqual(goalie_ids_from_rows([
            dict(playerId=1, goalieFullName="Same Name"),
            dict(playerId=2, goalieFullName="Same Name"),
        ]), {})


if __name__ == "__main__":
    unittest.main()
