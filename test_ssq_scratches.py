import unittest

import ssq_official as nhl
from ssq_reports import evaluate
from test_ssq_combo_record import settled
from test_ssq_official import GAME, DAY, LEG, report, skater


class Scratches(unittest.TestCase):
    def setUp(self):
        self.box = dict(report(), gameOutcome=dict(lastPeriodType="REG"), playerByGameStats={
            "awayTeam": dict(forwards=[skater(1,1,0)], defense=[]),
            "homeTeam": dict(forwards=[], defense=[])})
        goal = dict(teamAbbrev=dict(default="ANA"), strength="pp", eventId=3, playerId=1, assists=[])
        self.landing = dict(report(), summary=dict(scoring=[
            dict(periodDescriptor=dict(periodType="REG"), goals=[goal])]))
        self.rail = dict(seasonSeries=[report()], gameInfo={
            "awayTeam": dict(scratches=[dict(id=4)]), "homeTeam": dict(scratches=[])})

    def read(self, game, kind):
        return {"boxscore": self.box, "landing": self.landing, "right-rail": self.rail}[kind]

    def status(self):
        rows = nhl.fetch_rows(DAY, GAME, [LEG, dict(LEG, player_id=4)], read=self.read)
        self.assertEqual(rows[0]["Grade_Status"], "FINAL")
        return rows[1]["Grade_Status"]

    def test_final_scratch_and_wrong_team(self):
        self.assertEqual(self.status(), "VOID")
        self.rail["gameInfo"]["homeTeam"]["scratches"] = [dict(id=4)]
        self.assertEqual(self.status(), "NO_PLAYER")
        self.rail["gameInfo"]["awayTeam"]["scratches"] = []
        self.assertEqual(self.status(), "NO_PLAYER")

    def test_unavailable_or_wrong_game(self):
        self.rail["seasonSeries"][0]["id"] += 1
        self.assertEqual(self.status(), "NO_PLAYER")
        self.rail = {}
        self.assertEqual(self.status(), "NO_PLAYER")

    def test_dressed_player_takes_precedence(self):
        self.box["playerByGameStats"]["awayTeam"]["forwards"].append(skater(4,0,0))
        self.assertEqual(self.status(), "FINAL")

    def test_reduced_hit_miss_and_unresolved(self):
        e = settled()
        for t in e["lock"]["tickets"]:
            t["book"] = "BetMGM"
        row = e["games"]["2026020559"][0]
        row.update(Grade_Status="VOID", Void_Reason="Official NHL scratch", Scratch_Team="DAL")
        def result():
            return evaluate(e["lock"], e)[1]
        self.assertEqual(result(), {"SGP": "Hit", "SGP+": "Hit", "Parlay": "Review"})
        e["games"]["2026020560"][0]["Actual_Assists"] = 0
        self.assertEqual(result()["SGP+"], "Miss")
        e["games"]["2026020560"][0]["Grade_Status"] = "NO_PLAYER"
        self.assertEqual(result()["SGP+"], "Pending")
        row["Scratch_Team"] = "MIN"
        self.assertEqual(result()["SGP"], "Pending")
        row["Scratch_Team"] = "DAL"
        for t in e["lock"]["tickets"]:
            t["book"] = "Other"
        self.assertEqual(result()["SGP"], "Review")

