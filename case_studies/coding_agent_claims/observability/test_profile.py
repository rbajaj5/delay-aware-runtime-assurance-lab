import csv
import json
from pathlib import Path
import unittest

from audit import audit, summary
from export_replay import build, encode

ROOT = Path(__file__).resolve().parent
TRACES = ROOT / "traces"


class TestExport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((ROOT.parent/"results.json").read_text())
        cls.rows = audit((TRACES/"all.atif.jsonl").read_bytes())

    def test_rebuild_from_events_without_outcome_labels(self):
        inputs = {"horizon": self.data["horizon"], "runs": [
            dict(policy=r["policy"], trace=r["trace"]) for r in self.data["runs"]]}
        exports = build(inputs)
        self.assertEqual(set(exports), {p.name for p in TRACES.glob("*.jsonl")})
        for name,data in exports.items():
            saved = (TRACES/name).read_bytes()
            self.assertEqual(data.splitlines(), saved.splitlines(), name)

    def test_all_session_reconstructions(self):
        self.assertEqual(len(self.rows), 39)
        self.assertEqual(len({r["session"] for r in self.rows}), 39)
        for row in self.rows:
            r = [s for s in self.data["runs"] if s["policy"] == row["policy"]][row["case"]-1]
            self.assertEqual(row["lost"], "".join(r["accepted_but_overwritten"]))
            self.assertEqual(row["review"], "".join(r["review"]))
            self.assertEqual(row["blocked"], r["b_blocked"])
            self.assertEqual(row["wait"], r["b_wait_ticks"])
            self.assertEqual(row["stored"], "".join(r["final_lines"]))

    def test_exports_match_tables(self):
        for name,rows in (("sessions", self.rows), ("policies", summary(self.rows))):
            with (ROOT/f"{name}.csv").open(encoding="utf8") as f:
                self.assertEqual(list(csv.DictReader(f)), [
                    {k: "" if v is None else str(v) for k,v in r.items()} for r in rows])

    def test_status_is_not_preservation(self):
        hidden = [r["case"] for r in self.rows if r["two_successes"] and r["lost"]]
        self.assertEqual(hidden,[7,8,10,11])
        self.assertEqual(sum(r["old_grant_matching_base"] for r in self.rows
                             if r["policy"]=="timeout"),3)
        self.assertEqual(sum(r["errors"] for r in self.rows if r["policy"]=="fenced"),4)
        self.assertEqual(sum(bool(r["review"] and r["unanswered"]) for r in self.rows),2)

    def test_observation_loss_is_not_success(self):
        lines = (TRACES/"q07-timeout.atif.jsonl").read_bytes().splitlines()
        records = list(map(json.loads, lines))
        with self.assertRaisesRegex(ValueError,"missing destination"):
            audit(encode(records[:-1]))
        with self.assertRaisesRegex(ValueError,"missing destination"):
            audit(encode([r for r in records if r["type"]!="extension"]))

    def test_standalone_samples_and_order(self):
        for row in self.rows:
            if row["case"] in (7,10):
                raw = (TRACES/(row["session"]+".atif.jsonl")).read_bytes()
                self.assertEqual(audit(raw),[row])
                records = list(map(json.loads,raw.splitlines()))
                body = [r for r in records if r["type"]!="extension"]
                # Destination sequence, not physical line order, decides ties.
                extensions = [r for r in records if r["type"]=="extension"]
                self.assertEqual(audit(encode(body+extensions[::-1])),[row])
                with self.assertRaises(ValueError):
                    audit(encode(records+extensions[-1:]))
