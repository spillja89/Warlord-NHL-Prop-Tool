"""Offline SSQ lineup tests with synthetic markup, no live picks."""

from datetime import datetime
from unittest import TestCase, main
from unittest.mock import patch

from bs4 import BeautifulSoup
import requests

try:
    from . import slate_roles as roles
except ImportError:
    import slate_roles as roles


def html(raw):
    return BeautifulSoup(raw, "html.parser")


DAY = "2026-12-28"
WIRE = """<div class="page-title__secondary">Starting NHL lineups for December 28, 2026</div>
<div class="lineup is-nhl"><div class="lineup__abbr">LAK</div><div class="lineup__abbr">VAN</div>
<div class="lineup__time">9:30 PM ET</div>
<ul class="lineup__list is-visit">
<li class="lineup__title">POWER PLAY #1</li>
<li class="lineup__player"><a title="First Player">F. Player</a></li>
<li class="lineup__player"><a title="Second Player">S. Player</a></li>
<li class="lineup__player"><a title="Maybe Player">M. Player</a><span class="lineup__inj">DTD</span></li>
</ul><ul class="lineup__list is-home"><li class="lineup__player-highlight">
<a href="/hockey/player/test-goalie-333">T. Goalie</a> Confirmed</li></ul></div>"""
NHL = """<time datetime="2026-12-28T09:50:05">December 28</time><h1>Kings at Canucks projected lineups</h1>
<p>Kings projected lineup</p><p>First Player -- Third Player -- Another Player</p>
<p>Scratched: Second Player</p><p>Injured: Hurt Player (leg)</p>
<p>Canucks projected lineup</p><p>Home Defender -- Other Defender</p>"""
STATS = """<h1>2026-27 NHL Goalie Statistics</h1><table id="goalie_stats"><tr>
<td data-stat="team_name_abbr">VAN</td><td data-stat="name_display">Test Goalie</td>
<td data-stat="goalie_games">15</td><td data-stat="save_pct_goalie">.837</td>
<td data-stat="goals_against_avg">4.63</td></tr></table>"""
MP = [
    dict(
        name="Test Goalie",
        season="2026",
        situation="all",
        team="VAN",
        games_played="15",
        xGoals="42.6",
        goals="58",
        playerId="123",
    )
]


class TestRoles(TestCase):
    def setUp(self):
        self.coverage = dict(
            date=DAY,
            games={"99": dict(game="LAK@VAN", state="priced")},
            offers=[
                dict(
                    name=n + " Player",
                    team="LAK",
                    id=i,
                    game="LAK@VAN",
                    start_utc="2026-12-29T02:30:00Z",
                    game_id=99,
                )
                for i, n in enumerate(["First", "Second", "Maybe", "Missing", "Hurt"])
            ],
        )
        self.clock = patch.object(roles, "_now", return_value=datetime.fromisoformat(DAY + "T14:15:00Z"))
        self.clock.start()
        self.addCleanup(self.clock.stop)

    def collect(self, wire=WIRE):
        def fixture(url):
            if url == roles.WIRE:
                return html(wire)
            if url.startswith("https://www.nhl.com/"):
                return html(NHL)
            if url.endswith(".csv"):
                return MP
            if "hockey-reference" in url:
                return html(STATS)
            raise requests.ReadTimeout()

        with patch.object(roles, "_read", side_effect=fixture):
            return roles.collect(DAY, self.coverage)

    def test_status_overrides(self):
        obj = self.collect()
        p = obj["players"]
        self.assertEqual((p["0"]["status"], p["0"]["line"], p["0"]["unit"]), ("Projected", "L1", "PP1"))
        self.assertEqual(
            [p[str(i)]["status"] for i in range(1, 5)], ["Scratch", "Questionable", "Unknown", "Injured"]
        )
        self.assertIsNone(p["1"]["unit"])
        g = obj["goalies"]["VAN"]
        self.assertEqual(
            (g["name"], g["status"], g["sv"], g["gaa"], g["gsax"]),
            ("Test Goalie", "Confirmed", 0.837, 4.63, -15.4),
        )
        self.assertIsNone(obj["goalies"]["LAK"]["name"])

    def test_bad_source_isolated(self):
        for old, new in [("December 28", "December 27"), ("VAN", "NYI"), ("9:30", "9:45")]:
            obj = self.collect(WIRE.replace(old, new))
            self.assertIsNone(obj["players"]["0"]["unit"])
            self.assertEqual(obj["players"]["0"]["line"], "L1")
            self.assertEqual(obj["goalies"]["VAN"]["status"], "Unknown")
            self.assertTrue(obj["errors"])

    def test_identity_and_stats(self):
        self.coverage["offers"].append(dict(self.coverage["offers"][0], id=77))
        obj = self.collect()
        self.assertEqual(obj["players"]["77"]["status"], "Unknown")
        state = ("testgoalie", "Projected", "T. Goalie")
        result = roles._stats(state, {}, MP, 2026, "LAK", "url", "url")
        self.assertNotIn("gsax", result)
        result = roles._stats(state, {}, MP, 2025, "VAN", "url", "url")
        self.assertNotIn("gsax", result)

    def test_no_reads_for_closed(self):
        self.coverage["games"]["99"]["state"] = "closed"
        with patch.object(roles, "_read") as get:
            self.assertFalse(roles.collect(DAY, self.coverage)["players"])
            get.assert_not_called()

    def test_projected_fallback(self):
        markup = html("""<h1>Los Angeles Kings Lines</h1>Updated Dec 28, 2026, 9:00 AM ET
                      Dec 28, 9:30 PM ET at Vancouver Canucks Forward lines
                      <div class="projected-unit"><li data-projected="line"><span class="chip">L1</span>
                      <span class="player-name">First Player</span></li></div>""")
        start = datetime.fromisoformat("2026-12-29T02:30:00Z").astimezone(roles.ET)
        self.assertEqual(roles._projected(markup, "LAK", "VAN", start)["firstplayer"]["line"], "L1")
        with self.assertRaises(ValueError):
            roles._projected(markup, "LAK", "EDM", start)


if __name__ == "__main__":
    main()
