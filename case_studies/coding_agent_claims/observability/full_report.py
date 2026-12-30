"""Audit all seven nonempty subsets against the original, ordered Git records."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE / "triple-results"
FULL = ROOT / "full"
SIZES = {"pflag": 205, "uuid": 19, "mux": 10, "cobra": 105}
LABELS = ("A", "B", "C", "AB", "AC", "BC", "ABC")


def read(path):
    return json.loads(path.read_bytes())


def classify(values):
    if len(values) != 7 or not set(values) <= {"pass", "failed", "unavailable"}:
        raise ValueError("expected seven test results")
    if "unavailable" in values:
        return "incomplete"
    if "failed" in values[:6]:
        return "earlier_failure"
    return "all_pass" if values[-1] == "pass" else "joint_only"


def audit(name, log):
    cohorts = read(ROOT / "triples.json") + read(ROOT / "expanded.json")
    cohort, = [c for c in cohorts if c["Source"]["Project"].endswith("/" + name)]
    raw = read(ROOT / (name + ".json"))
    assert log["Source"] == cohort["Source"]
    assert len(raw) == len(cohort["Groups"]) == SIZES[name]
    seen, tips, joint, pair = set(), set(), set(), set()
    checks = log["Checks"]
    rows = []
    for i, (r, group) in enumerate(zip(raw, cohort["Groups"]), 1):
        assert r["Tips"] == group["Tips"] and len(set(r["Tips"])) == 3
        assert len(r["Joint"]) == 3 and len({x["Tree"] for x in r["Joint"]}) == 1
        tips.update(r["Tips"])
        refs = [log["Tips"][t] for t in r["Tips"]]
        refs.extend(x["Tree"] for x in r["Pairs"])
        refs.append(r["Joint"][0]["Tree"])
        pair.update(refs[3:6])
        joint.add(refs[6])
        seen.update(refs)
        values = [checks[t]["Status"] for t in refs]
        for ref in refs:
            check = checks[ref]
            if check["Status"] == "pass":
                assert check["Passed"] == -1 if log.get("NoFlags") else check["Passed"] > 0
                assert not check.get("Problems")
            else:
                assert check["Problems"]
        new_names = set()
        if "unavailable" not in values and values[-1] == "failed":
            new_names = set(checks[refs[-1]]["Problems"])
            for ref in refs[:6]:
                new_names.difference_update(checks[ref].get("Problems", []))
        rows.append(dict(project=name, group=i, **dict(zip(LABELS, values)),
                         result=classify(values), joint_tree=refs[-1],
                         new_failure_names=";".join(sorted(new_names))))
    assert set(log["Tips"]) == tips and set(checks) == seen
    outcomes = Counter(r["result"] for r in rows)
    hist = Counter(c["Status"] for c in checks.values())
    pairs_ok = [r for r in rows if all(r[k] == "pass" for k in LABELS[3:6])]
    qualified = [r for r in rows if all(r[k] == "pass" for k in LABELS[:6])]
    summary = dict(project=name, groups=len(rows), unique_trees=len(checks),
                   trees_pass=hist["pass"], trees_fail=hist["failed"],
                   trees_unavailable=hist["unavailable"], unique_pairs=len(pair),
                   unique_joint=len(joint), new_joint_trees=len(joint - pair - set(log["Tips"].values())),
                   pair_green=len(pairs_ok), pair_green_joint_fail=sum(r["ABC"] == "failed" for r in pairs_ok),
                   six_green=len(qualified), joint_fail=sum(r["ABC"] == "failed" for r in rows),
                   all_pass=outcomes["all_pass"], earlier_failure=outcomes["earlier_failure"],
                   joint_only=outcomes["joint_only"], incomplete=outcomes["incomplete"],
                   new_names=sum(bool(r["new_failure_names"]) for r in rows))
    return summary, rows


def report(folder=FULL, mode="primary"):
    summaries, groups = [], []
    for name in SIZES:
        alternate = mode != "primary" and name == "cobra"
        log = read(folder / (name + ("-" + mode if alternate else "") + ".json"))
        assert log.get("NoFlags", False) == alternate
        if alternate:
            original = read(folder / "cobra.json")
            assert all(log[k] == original[k] for k in ("Source", "Dependencies", "Go", "Git", "OS", "Arch", "Tips"))
            if mode == "era":
                assert log["SpringPin"] == "db78b3f83a8d9270e6bdab11e0b94c26963ab3d2"
                early = set(log["SpringTrees"])
                assert len(early) == 127 and early < log["Checks"].keys()
                for row in read(ROOT / "cobra.json"):
                    refs = [log["Tips"][tip] for tip in row["Tips"]]
                    refs += [p["Tree"] for p in row["Pairs"]] + [row["Joint"][0]["Tree"]]
                    assert len({ref in early for ref in refs}) == 1
        summary, rows = audit(name, log)
        summaries.append(summary)
        groups.extend(rows)
    total = {k: sum(r[k] for r in summaries) if k != "project" else "total"
             for k in summaries[0]}
    return summaries + [total], groups


def write(file, rows):
    with file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, help="import fresh sweep-NAME/checks.json files")
    args = parser.parse_args()
    if args.cache:
        files = {}
        for filename in [*SIZES, "cobra-plain", "cobra-era"]:
            name = filename.split("-")[0]
            directory = args.cache / ("sweep-" + filename)
            assert read(directory / (name + ".json")) == read(ROOT / (name + ".json"))
            log = read(directory / "checks.json")
            audit(name, log)
            files[filename] = log
        assert len({(d["Go"], d["Git"], d["OS"], d["Arch"]) for d in files.values()}) == 1
        FULL.mkdir(exist_ok=True)
        for name, log in files.items():
            (FULL / (name + ".json")).write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    for mode in ("primary", "plain", "era"):
        suffix = "" if mode == "primary" else "-" + mode
        summaries, groups = report(mode=mode)
        write(FULL / f"groups{suffix}.csv", groups)
        write(FULL / f"summary{suffix}.csv", summaries)
        print(mode, summaries[-1])
