"""Offline only. Fixtures use fabricated skaters and lines, and disposable research folders."""

import csv
import io
import json
import os
import sys
import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slate_inputs as slate

DAY = "2026-12-28"
NOW = datetime.fromisoformat("2026-12-28T14:20:00Z")
FIXTURE = dict(
    gameDate=DAY,
    gameType=2,
    season=20262027,
    id=2026020021,
    gameState="FUT",
    gameScheduleState="OK",
    startTimeUTC="2026-12-29T02:30:00Z",
    awayTeam=dict(abbrev="LAK"),
    homeTeam=dict(abbrev="VAN"),
)
OFFER = dict(
    id=7000001,
    name="Test One",
    team="LAK",
    game_id=FIXTURE["id"],
    game="LAK@VAN",
    start_utc=FIXTURE["startTimeUTC"],
)
HISTORY = [
    dict(FIXTURE, gameDate=f"2026-12-{n:02}", id=2026020000 + n, gameState="OFF") for n in range(1, 21)
]
LOGS = [
    dict(
        gameId=g["id"],
        gameDate=g["gameDate"],
        goals=0,
        assists=1,
        points=1,
        shots=3,
        powerPlayGoals=0,
        powerPlayPoints=int(g["id"] % 2 == 0),
        toi="17:01",
        teamAbbrev="LAK",
        opponentAbbrev="VAN",
        homeRoadFlag="R",
    )
    for g in HISTORY
]


def read_json(url):
    if "score/" in url:
        return dict(
            games=[
                FIXTURE,
                dict(
                    FIXTURE,
                    id=2026020022,
                    gameState="LIVE",
                    awayTeam=dict(abbrev="BUF"),
                    homeTeam=dict(abbrev="DAL"),
                ),
            ]
        )
    if "roster/" in url:
        return dict(
            forwards=[dict(id=7000001, firstName=dict(default="Test"), lastName=dict(default="One"))],
            defensemen=[],
        )
    if "game-log/" in url:
        return dict(seasonId=20262027, gameTypeId=2, gameLog=[*LOGS, dict(LOGS[0], gameDate=DAY)])
    if "club-schedule" in url:
        return dict(games=HISTORY + [FIXTURE])
    if "right-rail" in url:
        return dict(teamGameStats=[dict(category="powerPlay", awayValue="1/2", homeValue="0/0")])
    raise AssertionError("Unexpected request " + url)


def samples(source):
    skater = source == "skaters"
    for g in HISTORY:
        for team in (["LAK"] if skater else ["LAK", "VAN"]):
            for strength in ("all", "5on5", "5on4", "4on5"):
                row = dict.fromkeys((slate.SKATER if skater else slate.CLUB).values(), "1")
                row.update(
                    season="2026",
                    gameDate=g["gameDate"].replace("-", ""),
                    gameId=str(g["id"]),
                    team=team,
                    playerTeam=team,
                    opposingTeam="VAN" if team == "LAK" else "LAK",
                    playerId="7000001",
                    situation=strength,
                )
                if skater:
                    row.update(
                        icetime="180",
                        I_F_goals="0",
                        I_F_shotsOnGoal="3",
                        I_F_secondaryAssists="0",
                        OnIce_F_xGoals="0.5" if g["id"] > 2026020015 else "0.2",
                    )
                else:
                    row["iceTime"] = "240"
                yield row


def fake_feed(source, year, work):
    path = work / source
    f = io.StringIO()
    rows = list(samples(source))
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
    if source == "skaters":
        with ZipFile(path, "w") as z:
            z.writestr(f"{year}.csv", f.getvalue())
    else:
        path.write_text(f.getvalue(), encoding="utf8")
    return path, dict(sha256=slate.digest(path))


class Slate(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "daily"
        self.root.mkdir()
        self.data = self.root / "research" / DAY
        self.coverage = self.root / "coverage.json"
        snap = dict(
            date=DAY,
            observed=NOW.isoformat(),
            games={
                "2026020021": dict(game="LAK@VAN", state="priced"),
                "2026020022": dict(game="BUF@DAL", state="closed"),
            },
            offers=[OFFER, dict(OFFER, id=7000002), dict(OFFER, game_id=2026020022), OFFER],
        )
        self.coverage.write_text(json.dumps(snap), encoding="utf8")
        for change in [
            patch.object(slate, "HERE", self.root),
            patch.object(slate, "BASELINE", self.root / "none"),
            patch.object(slate, "fetch", side_effect=read_json),
            patch.object(slate, "download", fake_feed),
            patch.object(slate.w, "now", return_value=NOW),
            patch.object(slate.requests, "get", side_effect=AssertionError("No network")),
        ]:
            change.start()
            self.addCleanup(change.stop)

    def rows(self, file):
        with (self.data / file).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    def test_collect_and_reuse(self):
        result = slate.collect(DAY, self.coverage)
        self.assertEqual((result["covered_players"], result["valid_players"]), (2, 1))
        self.assertEqual(result["games"]["2026020022"]["state"], "closed")
        self.assertTrue(any("7000002" in ident for ident, _ in result["gaps"]))
        player = json.loads((self.data / "players.json").read_bytes())["7000001"]
        self.assertEqual(len(player["games"]), 20)
        self.assertEqual(player["form"]["L10"]["PPP"], "5/10")
        self.assertEqual(player["form"]["L10"]["team_ppg"], 10)
        self.assertEqual(player["form"]["L10"]["ppp_involvement_pct"], 50)
        rows = {(r["strength"], r["window"]): r for r in self.rows("skater_splits.csv")}
        self.assertEqual(len(rows), 18)
        self.assertEqual(float(rows["5on4", "L5"]["onIce_xGF_pg"]), 0.5)
        self.assertEqual(float(rows["5on4", "prior5"]["onIce_xGF_pg"]), 0.2)
        self.assertEqual(len(self.rows("team_splits.csv")), 36)
        pp = {(r["team"], r["window"], r["side"]): r for r in self.rows("official_pp.csv")}
        self.assertEqual(float(pp["VAN", "L5", "PK"]["pct"]), 50)
        self.assertEqual(pp["VAN", "season", "PP"]["pct"], "")
        self.assertEqual(pp["VAN", "season", "PP"]["zero_chances"], "20")
        with patch.object(slate, "fetch", side_effect=AssertionError("No repeat calls")):
            self.assertEqual(slate.collect(DAY, self.coverage), result)
            self.coverage.write_bytes(self.coverage.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "changed"):
                slate.collect(DAY, self.coverage)

    def test_missing_game_does_not_shorten_windows(self):
        def partial(url):
            if "/2026020011/" in url:
                raise ValueError("Missing official PP")
            return read_json(url)

        with patch.object(slate, "fetch", side_effect=partial):
            result = slate.collect(DAY, self.coverage)
        self.assertEqual(result["valid_players"], 1)
        form = json.loads((self.data / "players.json").read_bytes())["7000001"]["form"]
        self.assertIsNone(form["L10"]["team_ppg"])
        self.assertEqual(form["L5"]["team_ppg"], 5)
        self.assertEqual(form["L10"]["PPP"], "5/10")
        self.assertNotIn("L10", {row["window"] for row in self.rows("official_pp.csv")})

    def test_identity_and_duplicate_strength(self):
        rows = list(samples("skaters"))
        rows.append(dict(rows[-2]))
        rows[1]["opposingTeam"] = "DET"
        gaps = []
        p = {7000001: dict(name="Test One", team="LAK", games=LOGS[::-1])}
        keys = {(r["strength"], r["window"]) for r in slate.strength(rows, p, DAY, 2026, True, gaps)}
        self.assertNotIn(("5on4", "L5"), keys)
        self.assertNotIn(("5on5", "season"), keys)
        self.assertIn(("5on5", "L5"), keys)
        self.assertIn(("5on4", "prior5"), keys)

    def test_different_date(self):
        with self.assertRaises(ValueError):
            slate.collect("2026-12-27", self.coverage)
        self.assertFalse(self.data.exists())

    def test_alternate_root_and_cache_identity(self):
        root = self.root.parent / "today" / DAY
        root.mkdir(parents=True)
        pid = OFFER["id"]
        raw = read_json("game-log/")
        path = root / f"player_{pid}.json"
        slate.w.write(path, raw)
        os.utime(path, (NOW.timestamp(), NOW.timestamp()))
        slate.w.write(root / "schedule.json", {"currentDate": DAY})
        rosters = {"LAK": {pid: OFFER["name"]}}
        row = slate.player(pid, OFFER, rosters, DAY, 20262027, raw)
        slate.w.write(root / "players.json", {str(pid): row})
        self.assertEqual(slate.cached_players(DAY, 20262027, {pid: OFFER}, rosters), {pid: row})
        self.assertEqual(slate.cached_players(DAY, 20262027, {pid: dict(OFFER, game_id=123)}, rosters), {})
        # A cache row with the right ID but wrong opponent must never be used.
        slate.w.write(
            root / "official_pp_games.json",
            [
                [2026020001, "2026-12-01", "LAK", "VAN", [1, 2], [0, 0], "NHL right-rail"],
                [2026020002, "2026-12-02", "LAK", "WPG", [0, 0], [1, 0], "NHL archive"],
            ],
        )
        alternate = self.root / "integration"
        result = slate.collect(DAY, self.coverage, alternate)
        self.assertEqual(result["valid_players"], 1)
        self.assertFalse(self.data.exists())
        self.assertTrue((alternate / DAY / "run.json").exists())
        urls = [args[0][0] for args in slate.fetch.call_args_list]
        self.assertFalse(any("game-log" in url or "2026020001/" in url for url in urls))
        self.assertTrue(any("2026020002/" in url for url in urls))

    def test_one_budget_and_cooldown(self):
        client = slate.NHLClient()
        elapsed = [100.0]
        starts = []
        responses = iter([200, 429, 200, 200])

        def get(*args, **kwargs):
            starts.append(elapsed[0])
            return Mock(status_code=next(responses), headers={"Retry-After": "17"})

        def wait(seconds):
            elapsed[0] += seconds

        with patch.object(client.http, "get", side_effect=get), patch.object(
            slate.time, "monotonic", side_effect=lambda: elapsed[0]
        ), patch.object(slate.time, "sleep", side_effect=wait):
            values = slate.gather("check", ["schedule", "roster", "player"], client.read, [])
        self.assertEqual(len(values), 3)
        self.assertAlmostEqual(starts[1] - starts[0], 1 / 1.5)
        self.assertGreaterEqual(starts[2] - starts[1], 17)
        self.assertGreater(starts[3] - starts[2], 1)

    def test_persistent_rate_limit_stops_network(self):
        client = slate.NHLClient()
        response = Mock(status_code=429, headers={})
        gaps = []
        with patch.object(client.http, "get", return_value=response) as get, patch.object(
            slate.time, "sleep"
        ):
            values = slate.gather("test", list(range(18)), client.read, gaps)
        self.assertEqual(values, {})
        self.assertEqual(len(gaps), 18)
        self.assertEqual(get.call_count, 2)


if __name__ == "__main__":
    unittest.main()
