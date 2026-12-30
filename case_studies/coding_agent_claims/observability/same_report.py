"""Collect the same-function screen and validate all seven nonempty cells."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
DATA = HERE / "same-function"
NAMES = "compress etcd fiber gin go go-git go-yaml mysql prometheus testify validator".split()
STATES = "A B C AB AC BC ABC".split()


def load(file):
    return json.loads(file.read_bytes())


def gather_prometheus(cache, rec):
    """Join disjoint suites; preserve timeout history and require repeats to agree."""
    plan = load(cache / "deps-prometheus" / "checks.json")
    book = dict(plan, Checks={})
    for folder in ("exec-prometheus", "retry-prometheus", "feature-prometheus",
                   "scoped-prometheus", "main-prometheus", "extended-prometheus"):
        path = cache / folder / "checks.json"
        if not path.exists():
            continue
        run = load(path)
        assert all(book[k] == run[k] for k in ("Source", "Go", "Git", "OS", "Arch", "Groups"))
        for key, check in run["Checks"].items():
            assert check["Suite"] == plan["Checks"][key]["Suite"]
            old = book["Checks"].get(key)
            if old is not None:
                if old["Status"] == "timeout":
                    rec.setdefault("timeouts", {})[key] = old
                else:
                    assert old == check, f"disagreement for {key}"
                    rec.setdefault("repeats", {})[key] = check
            book["Checks"][key] = check
    for key, check in plan["Checks"].items():
        if key not in book["Checks"]:
            assert check["Status"] == "resolved" and check["Function"].endswith(":main")
            book["Checks"][key] = dict(check, Status="not-measured", Reason="command package execution budget")
    return book


def verify_bases(git, meta):
    for group in meta["Groups"]:
        a, b, c = group["Tips"]
        for pair, base in zip([(a, b), (a, c), (b, c)], group["Bases"], strict=True):
            actual = subprocess.check_output(git + ["merge-base", "--all", *pair], text=True)
            assert actual.splitlines() == [base] and base not in pair


def collect(cache):
    records = {}
    for name in NAMES:
        source = cache / ("same-" + name)
        meta = load(source / "shared.json")
        merges = load(source / (name + ".json"))
        rec = {"screen": meta, "merges": merges, "runs": None}
        records[name] = rec
        if not meta["Groups"]:
            continue
        extra = cache / ("effects-" + name)
        if not extra.exists():
            extra = source
        assert load(extra / "shared.json") == meta
        assert load(extra / (name + ".json")) == merges
        rec["body_sha256_AB_AC_BC_ABC"] = load(extra / "effects.json")
        run = cache / ({"go": "recheck-go", "prometheus": "scoped-prometheus"}.get(name, "exec-" + name))
        assert load(run / "shared.json") == meta
        assert load(run / (name + ".json")) == merges
        book = gather_prometheus(cache, rec) if name == "prometheus" else load(run / "checks.json")
        rec["runs"] = book
        tip = meta["Source"]["Tip"]
        git = ["git", "--git-dir=" + str(cache / "history" / (name + ".git"))]
        verify_bases(git, meta)
        trees = dict(r.split() for r in subprocess.check_output(
            git + ["log", "--format=%H %T", tip], text=True).splitlines())
        rec["tips"] = {t: trees[t] for r in merges for t in r["Tips"]}
        for row in book["Checks"].values():
            if row["Status"] == "unavailable":
                diagnostic = (cache / ("diag-" + row["Tree"] + ".txt")).read_text(errors="replace")
                for token, reason in [("encoding alphabet includes duplicate", "startup panic"),
                                      ("cannot find package", "missing dependency"),
                                      ("module lookup disabled", "missing module"),
                                      ("build-output", "build error"),
                                      ("panic:", "startup panic")]:
                    if token in diagnostic:
                        row["Reason"] = reason
                        break
                else:
                    row["Reason"] = "no conclusive result"
    return records


def classify(status):
    if len(status) != 7 or not set(status) <= {"pass", "failed", "runtime-abort", "timeout", "unavailable", "no-tests", "not-measured"}:
        raise ValueError("bad cell set")
    if not set(status) <= {"pass", "failed"}:
        return "incomplete"
    if "failed" in status[:6]:
        return "earlier failure"
    return "joint only" if status[-1] == "failed" else "all pass"


def audit(records):
    screening, groups, cells = [], [], []
    assert set(records) == set(NAMES)
    for name, record in records.items():
        meta = record["screen"]
        project = meta["Source"]["Project"]
        merges = record["merges"]
        book = record["runs"]
        assert len(merges) == len(meta["Groups"] or []) == len(meta["Functions"] or [])
        screening.append(dict(project=project, commits=meta["Commits"], merges=meta["Merges"],
                              file_groups=meta["CommonFile"], function_groups=len(merges),
                              unreadable=meta["Unreadable"], pin=meta["Source"]["Tip"]))
        if not merges:
            assert book is None
            continue
        assert book["Source"] == meta["Source"]
        assert len(book["Groups"]) == len(merges)
        assert len(record["body_sha256_AB_AC_BC_ABC"]) == len(merges)
        seen = set()
        for i, r in enumerate(merges):
            group = book["Groups"][i]
            assert group["Group"] == i + 1
            assert meta["Groups"][i]["Tips"] == r["Tips"]
            assert len(set(r["Tips"])) == 3
            fn, = meta["Functions"][i]
            assert len(r["Joint"]) == 3 and len({m["Tree"] for m in r["Joint"]}) == 1
            refs = [record["tips"][c] for c in r["Tips"]]
            refs.extend(m["Tree"] for m in r["Pairs"])
            refs.append(r["Joint"][0]["Tree"])
            assert group["Cells"] == [tree + " " + fn for tree in refs]
            ab, ac, bc, abc = record["body_sha256_AB_AC_BC_ABC"][i]
            assert all(len(bytes.fromhex(x)) == 32 for x in (ab, ac, bc, abc))
            adds = "".join(k for k, h in zip("ABC", (bc, ac, ab)) if h != abc)
            results = [book["Checks"][k] for k in group["Cells"]]
            seen.update(group["Cells"])
            states = [v["Status"] for v in results]
            for key in group["Cells"]:
                if key in record.get("repeats", {}):
                    assert record["repeats"][key] == book["Checks"][key]
                if key in record.get("timeouts", {}):
                    prior = record["timeouts"][key]
                    assert prior["Status"] == "timeout" and prior["Suite"] == book["Checks"][key]["Suite"]
            common = set(results[0].get("Passed", []))
            for j, v in enumerate(results):
                assert v["Tree"] == refs[j] and v["Function"] == fn
                assert v["Suite"] == results[0]["Suite"]
                assert 0 <= v["Covered"] <= v["Blocks"]
                assert v["Status"] != "pass" or (v.get("Passed") and not v.get("Failed"))
                assert v["Status"] != "failed" or v.get("Failed")
                common.intersection_update(v.get("Passed", []))
                cells.append(dict(project=project, group=i+1, cell=STATES[j], tree=refs[j],
                                  status=states[j], reason=v.get("Reason",""), passed=len(v.get("Passed", [])),
                                  failed=";".join(v.get("Failed", [])), hit=v["Covered"], blocks=v["Blocks"]))
            groups.append(dict(project=project, group=i+1, function=fn, **dict(zip(STATES,states)),
                               result=classify(states), pairs_pass=states[3:6] == ["pass"]*3,
                               all_hit=all(v["Covered"] > 0 for v in results), common_passes=len(common),
                               changes_joint_body=adds, joint_body_sha256=abc))
        assert seen == book["Checks"].keys()
    return screening, groups, cells


def saved():
    return {k: load(DATA / (k + ".json")) for k in NAMES}


def report(records):
    tables = audit(records)
    print("commits, file triples, body triples:", *[sum(x[k] for x in tables[0])
          for k in ("commits", "file_groups", "function_groups")])
    print("groups:", Counter((r["result"], r["all_hit"]) for r in tables[1]))
    print("changes joint body:", Counter(r["changes_joint_body"] for r in tables[1]))
    print("distinct final bodies:", len({r["joint_body_sha256"] for r in tables[1]}))
    print("cells:", Counter(r["status"] for r in tables[2]))
    print("distinct checks:", Counter(v["Status"] for rec in records.values() if rec["runs"]
                                      for v in rec["runs"]["Checks"].values()))
    return tables


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions for the evidence checks.")
    cli = argparse.ArgumentParser()
    cli.add_argument("--cache", type=Path)
    args = cli.parse_args()
    records = collect(args.cache) if args.cache else saved()
    tables = report(records)
    DATA.mkdir(exist_ok=True)
    if args.cache:
        for name, record in records.items():
            (DATA / (name + ".json")).write_text(json.dumps(record, indent=2)+"\n", encoding="utf8")
    for name, rows in zip(("screen", "groups", "cells"), tables):
        with (DATA / (name + ".csv")).open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
