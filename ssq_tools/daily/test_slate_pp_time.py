"""Offline NHL event summary checks for SSQ. No odds or ledger writes."""

from datetime import date, timedelta
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch, Mock

try:
    from . import slate_pp_time as pp
except ImportError:
    import slate_pp_time as pp


DAY = date(2026, 12, 27)


def row(*values):
    return "<tr>" + "".join(f"<td>{x}</td>" for x in values) + "</tr>"


def team(name, player, seconds):
    return (
        row(name, "G", "A", "P", "+/-", "PN", "PIM", "TOI", "S", "A/B", "MS", "HT", "GV", "TK", "BS")
        + row("TOT", "SHF", "AVG", "PP", "SH", "EV")
        + row(
            "10",
            "L",
            player,
            "",
            "",
            "",
            "",
            "",
            "",
            "18:24",
            "21",
            "00:52",
            f"{seconds // 60:02}:{seconds % 60:02}",
            "00:00",
            f"{(1104-seconds)//60:02}:{(1104-seconds)%60:02}",
        )
    )


def page(n):
    played = (DAY - timedelta(days=n + 1)).strftime("%A, %B %d, %Y")
    return (
        f"<title>Event Summary</title><table>{row(played)}{row(f'Game {610-n:04}')}{row('Final')}"
        + team("UTAH MAMMOTH", "TEAM, OTHER", 90)
        + team("LOS ANGELES KINGS", "PLAYER, TEST", n * 20)
        + "</table>"
    ).encode()


def fixture(url, **kwargs):
    return Mock(url=url, content=page(610 - int(url[-8:-4])), status_code=200)


class TestPPMinutes(TestCase):
    def setUp(self):
        self.games = [
            dict(
                gameId=2026020610 - i,
                homeRoadFlag="H",
                teamAbbrev="LAK",
                opponentAbbrev="UTA",
                gameDate=(DAY - timedelta(days=i + 1)).isoformat(),
                toi="18:24",
            )
            for i in range(10)
        ]
        self.players = {"1": dict(id=1, name="Test Player", games=self.games)}
        p = patch.object(pp.time, "sleep")
        p.start()
        self.addCleanup(p.stop)

    def trial(self, path=None):
        return pp.collect(DAY.isoformat(), self.players, path)

    def test_exact_averages_and_cache(self):
        with TemporaryDirectory() as cache, patch.object(pp.requests, "get", side_effect=fixture) as fetch:
            self.players["2"] = dict(id=2, name="Absent Player", games=self.games)
            result = self.trial(cache)
            self.assertEqual(self.trial(cache)["players"], result["players"])
            self.assertEqual(fetch.call_count, 10)
        p = result["players"]["1"]
        self.assertEqual((p["L5"], p["prior5"], p["L10"]), (40, 140, 90))
        self.assertIsNone(result["players"]["2"]["L10"])
        self.assertTrue(p["url"].endswith("/20262027/ES020610.HTM"))

    def test_matching(self):
        for field, value in [("toi", "19:00"), ("homeRoadFlag", "R"), ("opponentAbbrev", "CGY")]:
            with patch.dict(self.games[0], {field: value}), patch.object(
                pp.requests, "get", side_effect=fixture
            ):
                p = self.trial()["players"]["1"]
                self.assertIsNone(p["L5"])
                self.assertIsNone(p["L10"])
                self.assertEqual(p["prior5"], 140)

    def test_malformed(self):
        for key, new in [
            (b"Game 0610", b"Game 0611"),
            (b"December 26", b"December 27"),
            (b"Final", b"Live"),
            (b">PP<", b">SH<"),
            (b"00:00", b""),
        ]:
            with self.assertRaises(ValueError):
                pp._parse(page(0).replace(key, new), 2026020610, DAY - timedelta(days=1))

    def test_postgame_and_rate_limits(self):
        with patch.object(pp.requests, "get", return_value=Mock(status_code=429)) as fetch:
            with patch.dict(self.games[0], {"gameDate": DAY.isoformat()}):
                self.assertFalse(self.trial()["players"])
                fetch.assert_not_called()
            result = self.trial()
            self.assertLessEqual(fetch.call_count, 3)
            self.assertIsNone(result["players"]["1"]["L10"])
            self.assertIn("Rate limit", result["errors"][0])


if __name__ == "__main__":
    main()
