"""Offline acceptance tests. Synthetic observations never reach a live folder."""

import datetime as dt
import sys
import unittest
from pathlib import Path
from copy import deepcopy
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rank
from ssq_rankings import PROPS, mark_tickets, unpack
from today.windows import metric, windows

T = "2026-12-28T14:15:00Z"
START = "2026-12-29T02:30:00Z"
DAY = T[:10]


def fixture(gp=20):
    g = dict(game="LAK@VAN", start_utc=START, state="priced")
    q = dict(game=g["game"], start_utc=START, team="LAK", id=12, name="Test Player", game_id=54)
    offers = [
        dict(
            q,
            market=m,
            line=v,
            book=book,
            price=odds,
            observed=T,
            url="https://example.org/line",
            proof="test",
        )
        for m, v in PROPS
        for book, odds in [("BetMGM", 140), ("DraftKings", 125)]
    ]
    games = []
    for i in range(20):
        goals = int(i % 2 == 0)
        games.append(
            dict(
                gameDate=(dt.date.fromisoformat(DAY) - dt.timedelta(days=i + 1)).isoformat(),
                gameId=2026020010 + i,
                goals=goals,
                assists=1,
                points=1 + goals,
                shots=3,
                powerPlayPoints=goals,
                powerPlayGoals=0,
                toi="18:50",
                seconds=1130,
                opponentAbbrev="EDM",
            )
        )
    p = dict(
        q,
        opponent="VAN",
        source="https://example.org/log",
        games=games[:gp],
        form={
            win: dict(
                metric(group),
                ppp_points=sum(r["powerPlayPoints"] for r in group),
                team_ppg=len(group),
                ppp_involvement_pct=50,
            )
            for win, group in windows(games[:gp])
        },
    )
    roles = dict(
        date=DAY,
        observed=T,
        players={
            "12": dict(
                status="Projected",
                team="LAK",
                line="L1",
                unit="PP1",
                name=q["name"],
                url="https://example.org/roles",
            )
        },
        goalies={"VAN": dict(name="Goalie", sv=0.91, status="Confirmed")},
    )
    data = dict(roles=roles, players={"12": p}, games={"54": g}, sk={}, tm={}, pp={})
    # Team histories stay complete even for a player returning from injury.
    for win, group in windows(games):
        f = p["form"].get(win, metric(group))
        rec = {k: f[k] for k in ("last", "first", "gp")}
        for mode in ("all", "5on5", "5on4"):
            if win not in p["form"]:
                continue
            data["sk"]["12", win, mode] = dict(
                rec,
                team="LAK",
                min_per_game=3 if mode == "5on4" else 16,
                SOG_pg=3,
                attempts_pg=6,
                ixG_pg=0.31,
                primary=3,
                primary_pg=0.33,
                onIce_xGF_pg=0.45,
            )
        for team in ("LAK", "VAN"):
            for mode in ("5on5", "5on4", "4on5"):
                data["tm"][team, win, mode] = dict(rec, xGF60=3, xGA60=3, SF60=30, SA60=30, GF60=3, GA60=3)
            for mode in ("PP", "PK"):
                data["pp"][team, win, mode] = dict(
                    rec,
                    pct=80 if mode == "PK" else 20,
                    opps_pg=3,
                    goals=6,
                    opps=30,
                    games_1plus=5,
                    games_2plus=1,
                )
    return dict(offers=offers, date=DAY, observed=T), data


class TestRanks(unittest.TestCase):
    def setUp(self):
        self.scan, self.data = fixture()

    def run_case(self):
        return unpack(rank.build(self.scan, self.data, T), DAY)

    def test_all_props_and_one_best_valid_price(self):
        s = self.run_case()
        self.assertEqual([r["rank"] for r in s["rows"]], list(range(1, 7)))
        self.assertEqual({r["prop"] for r in s["rows"]}, set(PROPS.values()))
        self.assertTrue(
            all(r["prop_rank"] == 1 and r["price"] == 140 and r["be"] == 41.667 for r in s["rows"])
        )
        p = next(r for r in s["rows"] if r["prop"] == "PPP 0.5")
        self.assertEqual([x[1] for x in p["forms"]], ["3/5", "5/10", "10/20", "10/20"])
        self.assertIn("5 of 10", p["why"])
        self.assertIn("Goalie", p["goalie"])
        self.assertEqual(p["role"], "Projected · L1 · PP1")

    def test_prices_and_conflicts(self):
        self.scan["offers"] += [
            dict(self.scan["offers"][0], price=190),
            dict(self.scan["offers"][1], price=250, observed="2026-12-28T13:00:00Z"),
        ]
        s = self.run_case()
        self.assertEqual(len(s["rows"]), 6)
        self.assertEqual(next(r["price"] for r in s["rows"] if r["prop"] == "Points 0.5"), 125)
        self.assertEqual(sum(s["excluded"].values()), 2)

    def test_short_history_boundaries_all_six_markets(self):
        for gp in (9, 10, 11, 17, 19, 20):
            with self.subTest(gp=gp):
                self.scan, self.data = fixture(gp)
                self.assertEqual(bool(rank.pp_subjects(self.data["players"], self.data["roles"])), gp >= 10)
                self.data["times"] = {"12": {"L5": 120, "prior5": 90, "L10": 105}}
                s = self.run_case()
                if gp == 9:
                    self.assertEqual(s["excluded"], {"Fewer than 10 appearances": 6})
                    self.assertFalse(s["rows"])
                    continue
                self.assertEqual({r["prop"] for r in s["rows"]}, set(PROPS.values()))
                if gp == 20:
                    self.assertTrue(all("sample_games" not in r for r in s["rows"]))
                    self.assertEqual(s["rows"][0]["forms"][2][0], "L20")
                    continue
                for row in s["rows"]:
                    self.assertEqual(row["sample_games"], gp)
                    self.assertFalse(row["locked"])
                    self.assertEqual([f[0] for f in row["forms"]], ["L5", "L10", "Season"])
                    self.assertTrue(row["forms"][-1][1].endswith(f"/{gp}"))
                    self.assertIn("Small sample", row["why"])
                    self.assertNotIn("last 20", row["why"])
                    self.assertTrue(all(c[2] == "—" for c in row["player_rows"]))
                    self.assertEqual(row["matchup"][0][2], "3.00")
                pp = next(r for r in s["rows"] if r["prop"] == "PPP 0.5")
                self.assertEqual(pp["forms"][-1][1], f"{(gp+1)//2}/{gp}")
                self.assertEqual(next(c[3] for c in pp["player_rows"] if c[0].startswith("PP time")), "1:45")
                # 3 hits in L5, 2 in the prior 5 and every other older game.
                expected = (3 * 4 + 2 * 3 + 2 * ((gp - 9) // 2)) / (35 + 2 * (gp - 10))
                self.assertEqual(pp["parts"][0], round(30 * expected, 2))

    def test_short_history_still_requires_verified_inputs(self):
        self.scan, self.data = fixture(17)
        self.data["roles"]["players"]["12"]["status"] = "Scratch"
        self.assertFalse(self.run_case()["rows"])
        self.data["roles"]["players"]["12"].update(status="Projected", unit=None)
        self.assertFalse(rank.pp_subjects(self.data["players"], self.data["roles"]))
        self.assertEqual(len(self.run_case()["rows"]), 5)
        self.data["sk"].pop(("12", "L10", "5on4"))
        self.assertFalse(self.run_case()["rows"])
        for key, value in (("gameDate", DAY), ("gameId", 2026020011)):
            self.scan, self.data = fixture(10)
            self.data["players"]["12"]["games"][0][key] = value
            self.assertFalse(self.run_case()["rows"])

    def test_sample_label_and_denominator_survive_round_trip(self):
        doc = rank.build(*fixture(17), T)
        for wrong in (None, 9, 16, 20):
            bad = deepcopy(doc)
            if wrong is None:
                del bad["rows"][0]["sample_games"]
            else:
                bad["rows"][0]["sample_games"] = wrong
            with self.assertRaises(ValueError):
                unpack(bad, DAY)
        for col, wrong in ((0, "L20"), (1, "12/20"), (2, "999%")):
            bad = deepcopy(doc)
            bad["rows"][0]["forms"][-1][col] = wrong
            with self.assertRaises(ValueError):
                unpack(bad, DAY)

    def test_strength_of_opponent_and_goalie(self):
        scores = lambda: {r["prop"]: r["score"] for r in self.run_case()["rows"]}
        a = scores()
        self.data["roles"]["goalies"]["VAN"]["sv"] = 0.87
        b = scores()
        self.assertEqual(a["SOG 2.5"], b["SOG 2.5"])
        self.assertGreater(b["Goals 0.5"], a["Goals 0.5"])
        for w in ("season", "L10"):
            self.data["tm"]["VAN", w, "4on5"]["xGA60"] = 13
        self.assertGreater(scores()["PPP 0.5"], b["PPP 0.5"])
        self.data["roles"]["goalies"].clear()
        self.assertIn("unknown", self.run_case()["rows"][0]["goalie"])

    def test_missing_is_not_zero(self):
        self.data["sk"].pop(("12", "L5", "5on4"))
        p = next(r for r in self.run_case()["rows"] if r["prop"] == "PPP 0.5")
        self.assertEqual(next(r[-1] for r in p["player_rows"] if r[0] == "5v4 on-ice xGF / game"), "—")
        self.data["roles"]["players"]["12"]["unit"] = None
        self.assertEqual(len(self.run_case()["rows"]), 5)

    def test_scratches_and_stale_slates(self):
        for status in ("Scratch", "Injured", "Questionable", "Unknown"):
            self.data["roles"]["players"]["12"]["status"] = status
            self.assertFalse(self.run_case()["rows"])
        self.data["roles"]["players"]["12"]["status"] = "Projected"
        self.data["players"]["12"]["games"][0]["gameDate"] = DAY
        self.assertFalse(self.run_case()["rows"])

    def test_badge_uses_identity_without_price_edits(self):
        s = self.run_case()
        t = dict(date=DAY, odds=-160, legs=[dict(game_id=54, player_id=12, market="Points", line=1.5)])
        before = deepcopy(t)
        mark_tickets(s, [t])
        self.assertEqual([r["prop"] for r in s["rows"] if r["locked"]], ["Points 1.5"])
        self.assertEqual(before, t)

    def test_wrong_date_late_duplicate_or_corrupt_record_rejected(self):
        doc = rank.build(self.scan, self.data, T)
        with self.assertRaises(ValueError):
            unpack(doc, DAY, START)
        with self.assertRaises(ValueError):
            unpack(doc, "2026-12-27")
        for field, new in [("be", 12), ("prop_rank", 2), ("observed", START), ("player_rows", 999)]:
            bad = deepcopy(doc)
            bad["rows"][0][field] = new
            with self.assertRaises(ValueError):
                unpack(bad, DAY)
        doc["rows"].append(doc["rows"][0])
        with self.assertRaises(ValueError):
            unpack(doc, DAY)

    def test_new_file_only(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "doc.json"
            rank.write_new(path, {"data": 1})
            with self.assertRaises(FileExistsError):
                rank.write_new(path, {"data": 2})
            self.assertEqual(rank.read(path), {"data": 1})


if __name__ == "__main__":
    unittest.main()
