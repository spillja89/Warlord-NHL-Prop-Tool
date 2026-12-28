"""Offline tests for the SSQ rankings view and its report fragment."""

from copy import deepcopy
import unittest

from ssq_slate_view import render_slate, slate_html, _listing


def snapshot():
    props = ["Points 0.5", "Points 1.5", "Goals 0.5", "Assists 0.5", "SOG 2.5", "PPP 0.5"]
    observed = "2026-12-28T14:19:30Z"
    rows = []
    for i in range(144):
        for j, prop in enumerate(props):
            row = dict(
                rank=len(rows) + 1,
                prop_rank=i + 1,
                prop=prop,
                player=f"Test {i}",
                id=i + 1,
                game="LAK@VAN" if (i % 2 == 0) else "EDM@WSH",
                team="LAK" if i % 2 == 0 else "EDM",
                start_utc="2026-12-29T02:30:00Z",
                book="Bet & Book",
                price=210,
                be=32.258,
                observed=observed,
                url="https://example.org/price?a=b&c=d",
                score=78.5,
                role="Projected PP1",
                goalie="Expected starter",
                why="Higher recent usage.",
                risk="Limited chances.",
                forms=[
                    ["L5", "3/5", "60%", "0.8"],
                    ["L10", "5/10", "50%", "0.7"],
                    ["L20", "9/20", "45%", "0.55"],
                ],
                player_rows=[["On-ice PP xG/game", ".42", ".42", ".40", ".24", ".56"]],
                matchup=[["VAN 4v5 xGA/60", "10.54", "9.59", "7.41", "9.63", "5.91"]],
                sources=[["NHL log", "https://example.org/log"]],
                locked=i == 0 and j == 1,
            )
            rows.append(row)
    games = [
        dict(game=g, state="priced", ranked=len(rows) // 2, note="", counts=dict.fromkeys(props, 72))
        for g in ("LAK@VAN", "EDM@WSH")
    ]
    games.append(dict(game="NYI@NYR", state="closed", ranked=0, note="Game underway", counts={}))
    return dict(
        date="2026-12-28",
        observed=observed,
        method="Ranking details",
        props=props,
        rows=rows,
        games=games,
        excluded={"Missing prices": 5},
    )


class TestSlateView(unittest.TestCase):
    def test_download(self):
        slate = snapshot()
        before = deepcopy(slate)
        page = slate_html(slate)
        self.assertEqual(before, slate)
        self.assertEqual(page.count('<details class="sq-panel">'), 18)
        for s in (
            "Test 0",
            "Test 2",
            "Bet &amp; Book",
            "On locked card",
            "8:30 PM CT",
            "BE 32.3%",
            "8:19 AM CT",
            "VAN 4v5 xGA/60",
            "On-ice PP xG/game",
            "Prior 5",
            "L10 <b>5/10</b> 50%",
            "Game underway",
            "Missing prices (5)",
            *slate["props"],
        ):
            self.assertIn(s, page)
        self.assertNotIn("Test 3", page)
        self.assertNotIn("<html", page)
        self.assertIn("No ranked plays", _listing([]))

    def test_escaping_and_invalid_source(self):
        slate = snapshot()
        slate["rows"][0].update(player="<script>bad()</script>", why="<img src=x>", url="javascript:bad()")
        page = slate_html(slate)
        self.assertNotIn("<script>", page)
        self.assertNotIn("<img", page)
        self.assertNotIn("javascript:", page)
        self.assertIn("&lt;script&gt;", page)

    def test_streamlit_filtering(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_string(
            "from test_ssq_slate_view import render_slate, snapshot\n"
            "import streamlit as st\n"
            "with st.tabs(['SSQ', 'Results'])[0]:\n    render_slate(snapshot())"
        ).run()

        def cards():
            self.assertFalse(app.exception)
            return app.get("html")[-1].proto.body

        self.assertEqual(cards().count('<details class="sq-panel">'), 8)
        app.selectbox[0].select("Prop leaders").run()
        self.assertEqual(cards().count('<details class="sq-panel">'), 6)
        self.assertIn("Over 1.5 Points", cards())
        self.assertIn("Over 0.5 Points", cards())
        self.assertIn("Over 0.5 PPP", cards())
        app.selectbox[0].select("PPP 0.5").run()
        self.assertIn("#6 overall · #1 PPP 0.5", cards())
        app.selectbox[1].select("LAK@VAN").run()
        self.assertNotIn("EDM@WSH", cards())
        app.selectbox[-1].set_value(8).run()
        self.assertIn("#17 PPP 0.5", cards())
        app.selectbox[2].set_value(3).run()
        self.assertEqual(cards().count('<details class="sq-panel">'), 1)
        self.assertIn("#3 PPP 0.5", cards())
        app.selectbox[1].select("NYI@NYR").run()
        self.assertIn("No ranked plays", cards())


if __name__ == "__main__":
    unittest.main()
