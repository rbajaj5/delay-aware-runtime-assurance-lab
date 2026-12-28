import csv
import io
import json
import unittest

from audit import DATA, HERE, check_positions, replay_events, report, summarize


class AuditTest(unittest.TestCase):
    def test_physical_obligation_outlives_timeout(self):
        events = [
            dict(t=0, event="GRANT", pad=0, drone=0),
            dict(t=1, event="RELEASE", drone=0, reason="TIMEOUT"),
            dict(t=1, event="GRANT", pad=0, drone=4),
            dict(t=2, event="FINISH", drone=0),
            dict(t=3, event="DISARM", drone=0),
        ]
        self.assertEqual(replay_events(events, 4, 16, 100), ([(1, 0, 4, [0])], 0))

    def test_distinct_pads_and_completed_owner(self):
        events = [
            dict(t=0, event="GRANT", pad=0, drone=0),
            dict(t=0, event="GRANT", pad=1, drone=1),
            dict(t=1, event="FINISH", drone=0),
            dict(t=2, event="RELEASE", drone=0, reason="VERIFIED"),
            dict(t=2, event="GRANT", pad=0, drone=4),
        ]
        self.assertEqual(replay_events(events, 4, 16, 100), ([], 1))

    def test_verified_requires_finish(self):
        with self.assertRaisesRegex(ValueError, "invalid release"):
            replay_events([dict(t=0, event="GRANT", pad=0, drone=0),
                           dict(t=1, event="RELEASE", drone=0, reason="VERIFIED")],
                          4, 16, 100)

    def test_inconsistent_positions(self):
        cfg = dict(control_dt_s=1, duration_s=0, pad_count=4, drone_count=2)
        frame = dict(t=0, position=[(-7.5, 0, 0.4)] * 2, occupancy=[[], [], [], []])
        with self.assertRaisesRegex(ValueError, "occupancy"):
            check_positions(dict(events=[]), dict(events=[], frames=[frame]), cfg)

    def test_missing_duplicate_or_unmatched(self):
        for fault in ("missing", "duplicate", "digest"):
            data = json.loads((DATA / "summary.json").read_text())
            records = data["episodes"]
            if fault == "missing":
                records.pop()
            elif fault == "duplicate":
                records.append(records[0])
            else:
                records[0]["input_sha256"] = "0" * 64
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                summarize(data)

    def test_retained_runs_and_export(self):
        rows = summarize(json.loads((DATA / "summary.json").read_text()))
        report(rows, json.loads((DATA / "aggregates.json").read_text()))
        self.assertEqual((len(rows), sum(r["positions_checked"] for r in rows)), (48, 6))
        out = io.StringIO()
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        self.assertEqual(out.getvalue(), (HERE / "episodes.csv").read_text())


if __name__ == "__main__":
    unittest.main()
