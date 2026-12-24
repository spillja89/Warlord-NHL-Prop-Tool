import unittest
from unittest.mock import Mock, patch

import pandas as pd
import official_skater_history as sk


def _fixture():
    record = [2026020788, "2027-01-16", "CAR", "ANA", [1, 2, 146], [0, 1, 120]]
    identity = dict(id=record[0], gameDate=record[1], gameState="OFF", gameType=2,
                    season=20262027, awayTeam={"abbrev": "CAR"}, homeTeam={"abbrev": "ANA"})
    roster, tables = {}, []

    def tr(values):
        return "<tr>" + "".join(f"<td>{value}</td>" for value in values) + "</tr>"

    for offset, side in enumerate(("awayTeam", "homeTeam")):
        players = []
        tables.append(tr(["TOT", "SHF", "AVG", "PP", "SH", "EV"]))
        for number in range(1, 19):
            pid = 100 * offset + number
            players.append(dict(sweaterNumber=number, position="C", playerId=pid,
                                assists=int(pid == 2), powerPlayGoals=int(pid == 1)))
            time = "01:15" if number <= 5 else "00:00"
            tables.append(tr([number, "C"] + [""] * 10 + [time] + [""] * 12))
        roster[side] = dict(forwards=players, defense=[], goalies=[dict(playerId=900+offset)])
    event = ("<td>Game 0788</td>" + "".join(tables)).encode("ascii")
    goal = dict(strength="pp", playerId=1, teamAbbrev=dict(default="CAR"),
                assists=[dict(playerId=2), dict(playerId=900)])
    scoring = [dict(periodDescriptor=dict(periodType="REG"), goals=[goal])]
    return record, dict(identity, playerByGameStats=roster), dict(identity, summary=dict(scoring=scoring)), event


class SkaterHistoryTest(unittest.TestCase):
    def test_archive_subset_no_network(self):
        first = [2026020001, "2026-09-29", "FLA", "CAR", [0, 7, 712], [0, 6, 518]]
        with patch.object(sk, "_get", side_effect=AssertionError("Unexpected network call")):
            frame = sk.skater_report([first])
        self.assertEqual(set(frame.gameId), {2026020001})
        self.assertEqual(set(frame.teamAbbrev), {"FLA", "CAR"})
        self.assertEqual(len(frame), 36)
        self.assertEqual(frame.ppPoints.sum(), 0)
        self.assertGreater(frame.ppTimeOnIce.sum(), 0)
        with self.assertRaises(ValueError):
            sk.skater_report([first, first])
        with self.assertRaises(ValueError):
            sk.skater_report([first[:4] + [[1, 7, 712], first[5]]])

    def test_event_game_cache_and_sides(self):
        game, box, landing, event = _fixture()
        loader = Mock(return_value=box)
        self.addCleanup(sk._fetch.cache_clear)
        with patch.object(sk, "_get", side_effect=[Mock(json=lambda: landing), Mock(content=event)]) as get:
            result = sk.skater_report([game], box_loader=loader)
            pd.testing.assert_frame_equal(result, sk.skater_report([game], box_loader=loader))
        self.assertEqual(get.call_count, 2)
        loader.assert_called_once_with(game[0])
        players = result.set_index("playerId")
        self.assertEqual(len(players), 36)
        self.assertEqual(players.at[1, "ppTimeOnIce"], 75)
        self.assertEqual(players.at[1, "ppGoals"], 1)
        self.assertEqual(players.at[101, "ppGoals"], 0)
        self.assertEqual(players.at[2, "ppAssists"], 1)
        self.assertEqual(players.at[6, "ppTimeOnIce"], 0)
        self.assertEqual(players.ppPoints.sum(), 2)

    def test_rejects_bad_reports(self):
        game, box, landing, event = _fixture()
        for bad in [event.replace(b"0788", b"0787"), event.replace(b"01:15", b"01:65"),
                    event.replace(b"<td>PP</td>", b"<td>EV</td>"),
                    event.replace(b"<td>7</td>", b"<td>8</td>", 1)]:
            with self.assertRaises(ValueError):
                sk._parse(game, box, landing, bad)
        with self.assertRaises(ValueError):
            sk._parse(game, dict(box, gameState="LIVE"), landing, event)
        with self.assertRaises(ValueError):
            sk._parse(game, box, dict(landing, summary={"scoring": []}), event)
        with self.assertRaises(ValueError):
            sk._parse(game, box, dict(landing, gameDate="2027-01-17"), event)


if __name__ == "__main__":
    unittest.main()
