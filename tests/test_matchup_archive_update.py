import json
from datetime import date
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import update_matchup_archives as task


class ArchiveUpdate(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.tail = []
        for name in task.FILES:
            doc = json.loads(Path(task.__file__).with_name(name).read_bytes())
            self.tail.append(doc["games"][648])
            doc["games"] = doc["games"][633:641]
            doc["through"] = "2026-12-30"
            (self.root / name).write_text(json.dumps(doc), encoding="utf8")

    def snapshot(self):
        return [(self.root / f).read_bytes() for f in task.FILES]

    def test_repeat_no_reads_or_changes(self):
        with patch.object(task.nhl, "_scheduled", return_value=[self.tail[0][:4]]) as schedule, \
             patch.object(task, "_collect", return_value=self.tail) as collect:
            task.update(self.root, date(2027,1,1))
            once = self.snapshot()
            task.update(self.root, date(2027,1,1))
            self.assertEqual(once,self.snapshot())
            schedule.assert_called_once_with(date(2026,12,31),date(2027,1,1))
            collect.assert_called_once()
            for content in once:
                self.assertEqual(len(json.loads(content)["games"]),9)

    def test_failure_or_bad_schedule_never_advances(self):
        initial = self.snapshot()
        game = self.tail[0][:4]
        for rows in [[game], [game,game], [[game[0],"2027-01-01",*game[2:]]]]:
            with patch.object(task.nhl, "_scheduled", return_value=rows), \
                 patch.object(task, "_collect", side_effect=ValueError("missing boxscore")), \
                 self.assertRaises(ValueError):
                task.update(self.root,date(2027,1,1))
            self.assertEqual(initial,self.snapshot())

    def test_off_day_advances_only_watermark(self):
        initial = self.snapshot()
        with patch.object(task.nhl, "_scheduled", return_value=[]):
            task.update(self.root, date(2027,1,1))
        for old,new in zip(initial,self.snapshot()):
            self.assertEqual(json.loads(new),dict(json.loads(old),through="2026-12-31"))

    def test_inconsistent_history_refused(self):
        path = self.root/task.FILES[1]
        data=json.loads(path.read_bytes())
        data["games"].pop()
        path.write_text(json.dumps(data),encoding="utf8")
        initial=self.snapshot()
        with self.assertRaisesRegex(ValueError,"disagree"):
            task.update(self.root,date(2027,1,1))
        self.assertEqual(initial,self.snapshot())

