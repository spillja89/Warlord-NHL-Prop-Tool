"""Offline regression checks. Synthetic prices never enter the SSQ ledger."""
from datetime import datetime, timedelta
from unittest import TestCase, main
from pathlib import Path
import importlib.util
from bs4 import BeautifulSoup

spec=importlib.util.spec_from_file_location("ssq_coverage",Path(__file__).with_name('coverage.py'))
c=importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
def html(value):
    return BeautifulSoup(value,"html.parser")

class TestSlate(TestCase):
    def setUp(self):
        self.at=datetime.fromisoformat("2026-12-28T14:15:00Z")
        self.g=dict(gameDate='2026-12-28',gameState='FUT',gameScheduleState='OK',
                    startTimeUTC='2026-12-29T00:00:00Z',awayTeam=dict(abbrev='SJS'),homeTeam=dict(abbrev='WPG'))
    def test_cutoff(self):
        self.assertTrue(c.eligible(self.g,self.at))
        self.assertFalse(c.eligible(self.g,datetime.fromisoformat(self.g['startTimeUTC'])))
        for state in ['OFF','LIVE','FINAL']:
            self.assertFalse(c.eligible(dict(self.g,gameState=state),self.at))
    def test_double_name(self):
        def a(i):
            return f'<a href="/nhl/players/{i*36}/test-player">Test Player</a>'
        self.assertIn('testplayer',c.directory(html(a('1')*2)))
        self.assertNotIn('testplayer',c.directory(html(a('1')+a('2'))))
    def test_all_seven(self):
        # Dec 28 Central, including an early game and two UTC dates.
        starts=['2026-12-28T19:00:00Z']+['2026-12-29T00:00:00Z']*5+['2026-12-29T02:30:00Z']
        games=[dict(self.g,startTimeUTC=t) for t in starts]
        self.assertEqual(len(games),7)
        self.assertEqual(sum(c.eligible(g,datetime.fromisoformat(starts[0])) for g in games),6)
        for g in games:
            self.assertTrue(c.eligible(g,self.at))
            self.assertFalse(c.eligible(g,datetime.fromisoformat(g['startTimeUTC'])))
    def test_book_and_time(self):
        s="""<table><thead><tr><th>Player</th><th>Game</th><th>Best</th><th>Under</th>
        <th><span class="booklogo" title="BetMGM"></span></th></tr></thead>
        <tr data-name="test"><td><a>Test</a><span class="tm">SJ</span>
        <a class="hist-ico" href="/nhl/game/2026-12-28-a/history?m=hockey_points&s=over"></a></td>
        <td>SJ @ WPG Mon 7:00PM</td><td>+500</td><td>+900</td><td>1.5 o +125 u -155</td></tr></table>"""
        parse=lambda x:list(c.bulk(html(x),'Points',self.g,'SJS','Test'))
        self.assertEqual(parse(s)[0][:3],('BetMGM',1.5,125))
        for x in [s.replace('7:00','8:00'),s.replace('12-28','12-29'),s.replace('o +125','u +125'),s.replace('WPG','EDM')]:
            self.assertEqual(parse(x),[])
    def test_alt_and_stale(self):
        s="""<h1>Test Points</h1> Points sjs C NHL Odds updated Dec 28, 9:15 AM ET Next Game Dec 28 Props
        <div id="player-root" data-team="sjs" data-league="NHL" data-full-name="Test">
        <div class="prop-card" data-ppt="points">Points O/U 1.5 Hit rate vs Over 1.5 market
        <section class="pc-odds"><div class="pc-sec-head">Odds analysis</div><li class="oa-row">
        <span class="oa-name">BetMGM</span><span class="oa-odds">+155</span></li></section></div></div>"""
        parse=lambda x,t:list(c.optimal(html(x),t,self.g,'SJS','Test','Points'))
        self.assertEqual(parse(s,self.at)[0][:3],('BetMGM',1.5,155))
        self.assertEqual(parse(s.replace('Over','Under'),self.at),[])
        with self.assertRaises(ValueError):
            parse(s,self.at+timedelta(minutes=10))

if __name__=='__main__':
    main()
