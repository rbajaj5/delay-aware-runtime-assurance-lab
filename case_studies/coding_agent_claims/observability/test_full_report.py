import csv
import unittest

from full_report import FULL, LABELS, classify, read, report


class FullReplay(unittest.TestCase):
    def test_boundaries(self):
        ok = ["pass"] * 6
        self.assertEqual(classify(ok + ["failed"]), "joint_only")
        self.assertEqual(classify(["failed"] + ok), "earlier_failure")
        self.assertEqual(classify(["unavailable"] + ok), "incomplete")
        with self.assertRaises(ValueError):
            classify(ok)

    def test_published(self):
        for mode in ("primary", "plain", "era"):
            totals, rows = report(mode=mode)
            suffix = "" if mode == "primary" else "-" + mode
            for key, expected in [("summary", totals), ("groups", rows)]:
                with (FULL / (key + suffix + ".csv")).open(newline="") as f:
                    self.assertEqual(list(csv.DictReader(f)),
                                     [{k: str(v) for k, v in r.items()} for r in expected])
            self.assertEqual(len({(r["project"], r["group"]) for r in rows}), 339)
            self.assertEqual(totals[-1]["unique_trees"], 567)
            self.assertEqual(len({(r["project"], r["joint_tree"]) for r in rows}), 224)
            self.assertTrue(all(r[k] in ("pass", "failed") for r in rows for k in LABELS))
            failed = [r for r in rows if r["ABC"] == "failed"]
            self.assertEqual(len(failed), {"primary": 117, "plain": 97, "era": 12}[mode])
            self.assertTrue(all("failed" in (r["AB"], r["AC"], r["BC"]) for r in failed))
            self.assertTrue(all(not r["new_failure_names"] for r in failed))

    def test_environment_comparison(self):
        primary, plain, era = [read(FULL / (x + ".json"))
                               for x in ("cobra", "cobra-plain", "cobra-era")]
        early = set(era["SpringTrees"])
        for tree in primary["Checks"]:
            self.assertEqual(primary["Checks"][tree]["Status"], "failed")
            self.assertEqual(plain["Checks"][tree]["Status"], "failed" if tree in early else "pass")
            self.assertEqual(era["Checks"][tree]["Status"], "pass")
