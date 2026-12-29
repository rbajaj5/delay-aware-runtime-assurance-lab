"""Regression checks for the synthetic two-writer schedules."""
import json
from pathlib import Path
import unittest

from replay import POLICIES, run


class ClaimsTest(unittest.TestCase):
    def test_both_overwrite_orders(self):
        for tick, erased in ((6, "A"), (8, "B")):
            with self.subTest(tick=tick):
                naive = run("timeout", tick, 0)
                guarded = run("fenced", tick, 0)
                self.assertEqual(naive["accepted_but_overwritten"], [erased])
                self.assertEqual(guarded["review"], ["A"])
                self.assertEqual(guarded["final_lines"], ["B"])

    def test_lost_receipt_after_success(self):
        self.assertTrue(run("proof_only", 4, None)["b_blocked"])
        self.assertEqual(run("fenced", 4, None)["final_lines"], ["A", "B"])

    def test_no_first_write(self):
        self.assertTrue(run("proof_only", None, None)["b_blocked"])
        guarded = run("fenced", None, None)
        self.assertEqual(guarded["final_lines"], ["B"])
        self.assertEqual(guarded["review"], [])

    def test_saved_runs_and_counts_from_events(self):
        data = json.loads(Path(__file__).with_name("results.json").read_text())
        schedules = {(a, b) for a in (2, 4, 6, 8) for b in (0, 4, None)}
        schedules.add((None, None))
        self.assertEqual(len(data["runs"]), 39)
        for policy in POLICIES:
            saved = [r for r in data["runs"] if r["policy"] == policy]
            expected = [run(policy, end, lag) for end, lag in schedules]
            self.assertCountEqual(saved, expected)
            lost = blocked = reviewed = wait = 0
            for row in saved:
                events = row["trace"]
                writes = [e for e in events if e[2] == "published"]
                if writes:
                    lost += len({e[1] for e in writes} - set(writes[-1][3]))
                reviewed += sum(e[2].startswith("rejected;") for e in events)
                grants = [e[0] for e in events if e[1:3] == ["B", "granted epoch 2"]]
                blocked += not grants
                wait += (grants[0] if grants else 12) - 1
            self.assertEqual(data["summary"][policy], dict(
                schedules=13, lost_accepted_edits=lost, blocked_at_horizon=blocked,
                rejected_for_review=reviewed, total_b_wait_ticks_capped=wait))
