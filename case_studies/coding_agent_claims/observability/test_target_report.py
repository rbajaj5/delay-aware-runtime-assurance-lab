"""Unit fixtures exercise the decision rule; only the retained runs count as evidence."""
import csv
import unittest

from target_report import OUT, compare, load, verify


class TargetReportTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(Status="pass", Cases=["a","b"]) for _ in range(7)]

    def test_case_level_regression_despite_unrelated_failure(self):
        self.rows[3] = dict(Status="failed", Cases=["b"], Failures=["a"])
        self.rows[-1] = dict(Status="failed", Cases=["a"], Failures=["b"])
        self.assertEqual(compare(self.rows,2), ("candidate",1,["b"]))
        self.rows[-1] = self.rows[3]
        self.assertEqual(compare(self.rows,2), ("failure also on controls",1,[]))

    def test_no_partial_credit(self):
        for v in (None, dict(Status="timeout"), dict(Status="failed", Failures=["a"]),
                  dict(Status="pass", Cases=["a","b"], Skipped=["c"]),
                  dict(Status="pass", Cases=["a","c"]), dict(Status="pass", Cases=["a","a"])):
            self.rows[5] = v
            self.assertEqual(compare(self.rows,2), ("incomplete",0,[]))

    def test_reject_mislabeled_source(self):
        raw = load(OUT/"observations.json")
        next(iter(raw["pairtags"]["Checks"].values()))["Generated"] = "wrong"
        with self.assertRaises(AssertionError):
            verify(raw)

    def test_retained_records(self):
        groups, cells = verify(load(OUT/"observations.json"))
        for name, records in (("groups",groups),("cells",cells)):
            with (OUT/(name+".csv")).open(newline="", encoding="utf8") as f:
                self.assertEqual(list(csv.DictReader(f)),
                                 [{k:str(v) for k,v in row.items()} for row in records])
        self.assertEqual([sum(r["result"]==s for r in groups)
                          for s in ("all pass","earlier failure only","incomplete")], [5,2,10])
        self.assertEqual(sum(r["clean_controls"] for r in groups),420)
        self.assertEqual(sum(r["joint_only"] for r in groups),0)


if __name__ == "__main__":
    unittest.main()
