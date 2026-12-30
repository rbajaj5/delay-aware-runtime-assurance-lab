import csv
import unittest

from same_report import DATA, audit, classify, saved


class TestSharedBodies(unittest.TestCase):
    def test_missing_is_not_green(self):
        for status in ("timeout", "runtime-abort", "not-measured", "unavailable", "no-tests"):
            self.assertEqual(classify(["pass"]*6+[status]), "incomplete")
        self.assertEqual(classify(["pass"]*6+["failed"]), "joint only")
        self.assertEqual(classify(["pass"]*5+["failed"]*2), "earlier failure")
        with self.assertRaises(ValueError):
            classify(["pass"]*6)

    def test_rebuild(self):
        data = saved()
        screen, groups, cells = audit(data)
        for key, table in zip(("screen", "groups", "cells"), (screen, groups, cells)):
            with (DATA / (key+".csv")).open(newline="") as f:
                self.assertEqual(list(csv.DictReader(f)),
                                 [{k: str(v) for k, v in row.items()} for row in table])
        self.assertEqual(len(screen), 11)
        self.assertEqual(sum(row["file_groups"] for row in screen), 369)
        self.assertEqual(len(groups), 17)
        self.assertTrue(all(g["changes_joint_body"] == "ABC" for g in groups))
        self.assertEqual(len({g["joint_body_sha256"] for g in groups}), 16)
        self.assertEqual(len(cells), 119)
        self.assertEqual(sum(g["pairs_pass"] for g in groups), 9)
        self.assertEqual(sum(g["all_hit"] for g in groups), 7)
        self.assertEqual(sum(g["result"] == "incomplete" for g in groups), 8)
        self.assertEqual(len({g["joint_body_sha256"] for g in groups if g["all_hit"]}), 6)
        self.assertTrue(all(g["ABC"] == "pass" for g in groups if g["pairs_pass"]))
        self.assertTrue(all(g["common_passes"] > 0 for g in groups if g["all_hit"]))
        for item in data.values():
            if item["runs"]:
                self.assertTrue(set(item.get("timeouts", {})) <= item["runs"]["Checks"].keys())

    def test_reject_tree_mixup(self):
        records = saved()
        records["fiber"]["runs"]["Groups"][0]["Cells"].reverse()
        with self.assertRaises(AssertionError):
            audit(records)

    def test_detect_redundant_edit(self):
        records = saved()
        hashes = records["fiber"]["body_sha256_AB_AC_BC_ABC"][0]
        hashes[3] = hashes[0]
        group = next(g for g in audit(records)[1] if g["project"] == "gofiber/fiber")
        self.assertEqual(group["changes_joint_body"], "AB")
