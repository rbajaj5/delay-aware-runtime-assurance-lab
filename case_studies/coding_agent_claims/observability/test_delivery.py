import csv
import json
import unittest
from copy import deepcopy

import delivery
import harbor_probe

ROOT = delivery.ROOT


class DeliveryTests(unittest.TestCase):
    def test_coverage_and_reproducibility(self):
        files = delivery.build()
        for name, content in files.items():
            self.assertEqual(
                content.splitlines(),
                (ROOT / "evidence" / name).read_bytes().splitlines(),
                name,
            )
        checks = list(csv.DictReader(files["challenges.csv"].decode().splitlines()))
        self.assertEqual(len(checks), 69)
        self.assertEqual(
            len({(c["session"], c["trajectory"], c["action"]) for c in checks}), 69
        )
        self.assertEqual(
            {(c["replay"], c["missing"], c["conflict"]) for c in checks},
            {("unchanged", "unknown", "rejected")},
        )

    def test_same_text_different_calls(self):
        retry = delivery.retry_case()
        calls = list(delivery.calls(retry).values())
        self.assertEqual(len(calls), 3)
        first, second = [r["event"]["step"]["actions"][0] for r in calls[1:]]
        self.assertEqual(first["arguments"], second["arguments"])
        self.assertNotEqual(first["action_id"], second["action_id"])
        for deliveries, expected in [(delivery.source("q07-timeout"), 2), (retry, 3)]:
            report = delivery.inspect(deliveries)
            self.assertEqual(
                (
                    report["writes"],
                    report["errors"],
                    report["unanswered"],
                    report["stored"],
                    report["lost"],
                ),
                (expected, 0, 0, "B", "A"),
            )

    def test_identity_scope_and_conflicts(self):
        rows = delivery.source("q07-timeout")
        step = rows[-4]
        other = {**step, "session_id": "other"}
        self.assertEqual(delivery.recover([step, other, deepcopy(step)]), [step, other])
        corrupt = deepcopy(step)
        corrupt["event"]["step"]["actions"][0]["arguments"]["snapshot"] = ["A", "B"]
        for pair in [[step, corrupt], [corrupt, step]]:
            with self.assertRaises(delivery.ConflictingDelivery):
                delivery.recover(pair)
        misplaced = {**rows[-1], "trajectory_id": "another-writer"}
        with self.assertRaises(delivery.ConflictingDelivery):
            delivery.recover([rows[-1], misplaced])

    def test_missing_destination_despite_successful_reply(self):
        with self.assertRaises(delivery.MissingEvidence) as ctx:
            delivery.inspect(delivery.source("q07-timeout")[:-1])
        self.assertEqual(
            ctx.exception.args[0], [("q07-timeout-B", "q07-timeout-B-publish_snapshot")]
        )


class SnapshotTests(unittest.TestCase):
    def test_stock_and_saved_adapter_results(self):
        data = json.loads((ROOT / "adapter_check.json").read_bytes())
        self.assertEqual(data["stock"], harbor_probe.probe("stock"))
        for pr in ("44", "58"):
            self.assertEqual(data[pr]["version"], harbor_probe.PINS[pr])
        self.assertEqual(
            data["44"]["parents"],
            {"rollout-desk": None, "rollout-worker": "desk", "rollout-peer": None},
        )
        self.assertIsNone(data["stock"]["parents"]["rollout-worker"])
        self.assertEqual(
            [r["event_ids"] for r in data["stock"]["compactions"]], [["b"], ["s"]]
        )
        self.assertEqual(
            data["58"]["compactions"],
            [
                {
                    "event_ids": ["b", "s"],
                    "tokens_after": 720,
                    "summary": "Inspect settings before writing.",
                }
            ],
        )

    def test_saved_stream_control_findings(self):
        data = json.loads((ROOT / "evidence/typescript.json").read_bytes())
        self.assertEqual(data["revision"], harbor_probe.PINS["57"])
        self.assertTrue(data["matchedWholeBuffer"])
        files = {
            f"{d}/{p.name}": []
            for d in ("traces", "evidence")
            for p in (ROOT / d).glob("*.jsonl")
        }
        self.assertEqual(data["files"], files)
        self.assertEqual(len(files), 16)
        self.assertEqual(
            {k: [f["rule_id"] for f in v] for k, v in data["controls"].items()},
            {
                "missingDestination": [],
                "replayedEvent": ["duplicate-event-id"],
                "malformedJson": ["invalid-json"],
            },
        )


if __name__ == "__main__":
    unittest.main()
