"""Validate history replay records and compare decisions without accessing live repositories."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "history-results"
RULES = ("review", "git", "combined", "suite", "test_union", "functions", "cross_check")


def evaluated(records):
    return all(x and x["Status"] == "pass" for x in records)


def score(folder):
    def read(name):
        return json.loads((folder / name).read_bytes())

    selected = read("selection.json")
    runs, audits = read("runs.json"), read("audits.json")
    pairs = [(s["Source"]["Project"], p) for s in selected for p in s["Scanned"] if not p.get("Skip")]
    assert len(runs) == len(audits) == len(pairs)
    assert len({r["Merge"] for r in runs}) == len(runs)
    rows = []
    for (repo, p), r, a in zip(pairs, runs, audits):
        assert all(p[k] == r[k] for k in ("Merge", "Base", "Owner", "Topic"))
        assert r["Merge"] == a["Merge"] and r["Project"] == a["Project"] == repo
        clean = bool(r.get("Tree"))
        assert r.get("Tree", "") == a["Candidate"]
        assert clean != bool(r.get("Conflict"))
        assert clean == bool(r.get("Combined")) == bool(a["MergedOwner"]) == bool(a["MergedTopic"])
        left, right, merged = r["Left"], r["Right"], r.get("Combined")
        if clean:
            missing = (set(left["Tests"] or []) | set(right["Tests"] or [])) - set(merged["Tests"] or [])
            assert sorted(missing) == (r["MissingTests"] or [])
        combined = clean and evaluated([merged])
        parents = evaluated([left, right])
        suite = combined and parents
        union = suite and not r["MissingTests"]
        preserved = union and not (r["OwnerChanged"] or r["TopicChanged"])
        both = evaluated((a["MergedOwner"], a["MergedTopic"]))
        rules = dict(zip(RULES, (False, clean, combined, suite, union, preserved, preserved and both)))
        for policy, reason in r["Decisions"].items():
            assert (reason == "merge") == rules[policy]
        rows.append(dict(repo=repo, commit=r["Merge"], left=left["Status"], right=right["Status"],
                         candidate=merged["Status"] if merged else "conflict",
                         tree_match=int(r.get("Tree") == r["RecordedTree"]) if clean else "",
                         stale=a["StaleOwner"]["Status"],
                         owner=a["MergedOwner"]["Status"] if clean else "",
                         topic=a["MergedTopic"]["Status"] if clean else "",
                         missing=len(r["MissingTests"] or []) if combined and parents else "",
                         **{k: int(v) for k,v in rules.items()}))
    return selected, runs, audits, rows


def summarize(rows):
    for rule in RULES:
        keep = [r for r in rows if r[rule]]
        counts = Counter((r["candidate"] for r in keep))
        yield dict(rule=rule, accepted=len(keep), reviews=len(rows)-len(keep),
                   passed=counts["pass"], failed=counts["failed"], unavailable=counts["unavailable"],
                   same_tree=sum(r["tree_match"] for r in keep),
                   owner_pass=sum(r["owner"]=="pass" for r in keep),
                   topic_pass=sum(r["topic"]=="pass" for r in keep))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?", default=ROOT)
    args = parser.parse_args()
    selected, runs, audits, rows = score(args.folder)
    print("screened", sum(len(s["Scanned"]) for s in selected))
    for name, data in (("pairs", rows), ("summary", list(summarize(rows)))):
        with (args.folder / (name+".csv")).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, list(data[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(data)
    print("Stale vs current tests, both parents and candidate green:",
          Counter(r["stale"] for r in rows if r["suite"]))
    events = json.loads((args.folder / "delivery.json").read_bytes())
    assert len(events) == len(rows)
    for event, r in zip(events, rows):
        assert event["Project"] == r["repo"] and event["Merge"] == r["commit"]
        if event["Status"] == "injected":
            assert event["Checked"] == event["Next"] != event["Blind"] == r["commit"]
    print("Delivery:", Counter(e["Status"] for e in events),
          "successors with Go edits:", sum(bool(e["Changed"]) for e in events))
    for r in summarize(rows):
        print(*r.values())


if __name__ == "__main__":
    main()
