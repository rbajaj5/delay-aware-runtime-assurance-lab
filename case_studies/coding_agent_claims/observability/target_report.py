"""Audit the generated Go tests without running upstream code or fetching data."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

from same_report import HERE, STATES, load, saved, audit

OUT = HERE / "targeted"
# Selection follows the previous nine evaluated groups, plus three failed builds.
BATCHES = (("etcd", "etcd", (1, 2, 3, 4, 5)), ("fiber", "pairtags", (1, 2)),
           ("go", "json", (1,)), ("prometheus", "storage", (8, 9)),
           ("prometheus", "flags", (1, 2)))
SIZES = {"etcd": (1, 1, 4, 8, 36), "fiber": (96, 96), "go": (5,),
         "prometheus": (336, 336, 6, 6, 6, 6, 6, 24, 180)}
EXAMPLE = "TestQueueTarget/queue.txt_gzip_downloadfalse_rangefalse_tagtrue"


def digest(raw):
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def collect(cache, directory):
    base = saved()
    batches = {}
    for project, tag, groups in BATCHES:
        run = cache / ("target-" + tag)
        book = load(run / "checks.json")
        assert book["Groups"] == base[project]["runs"]["Groups"]
        assert load(run / (project+".json")) == base[project]["merges"]
        assert load(run / "shared.json") == base[project]["screen"]
        wanted = {key for n in groups for key in book["Groups"][n-1]["Cells"]}
        assert book["Checks"].keys() <= wanted
        for n in groups:
            src = (run / f"group-{n:02d}.go.txt").read_bytes()
            key = f"{project}-{n}"
            (directory / (key + ".go.txt")).write_bytes(src)
            batches[key] = dict(test=digest(src), diff=load(run / f"lines-{n:02d}.json"))
        for k, row in book["Checks"].items():
            if row["Status"] in {"unavailable", "failed"}:
                logs = (cache / ("diag-"+row["Tree"]+".txt")).read_text(errors="replace")
                if "encoding alphabet includes duplicate" in logs:
                    row["Issue"] = "startup panic"
                elif "cannot find package" in logs:
                    row["Issue"] = "missing dependency"
                elif "invalid memory address or nil pointer" in logs:
                    row["Issue"] = "panic on empty map"
                elif "strong validator reused for compressed bytes" in logs:
                    row["Issue"] = "same strong ETag"
                else:
                    row["Issue"] = "check diagnostic"
        batches[tag] = {k: book[k] for k in ("Go", "OS", "Arch", "Git", "Source", "Checks")}
    # Keep the pilot separate: it compared against the input tag rather than
    # serving a second representation. Do not add repeated trials to N.
    pilot = cache / "target-fiber"
    if (pilot / "checks.json").is_file():
        (directory / "fiber-pilot.go.txt").write_bytes((pilot / "group-01.go.txt").read_bytes())
        batches["pilot"] = load(pilot / "checks.json")["Checks"]
    return batches


def compare(results, expected):
    if len(results) != 7:
        raise ValueError("seven snapshots required")
    observed = []
    for v in results:
        if not v or v["Status"] not in {"pass", "failed"} or v.get("Skipped"):
            return "incomplete", 0, []
        ok, bad = v.get("Cases", []), v.get("Failures", [])
        if len(ok)+len(bad) != expected or len(set(ok+bad)) != expected:
            return "incomplete", 0, []
        assert (v["Status"] == "failed") == bool(bad)
        observed.append((set(ok), set(bad)))
    names = observed[0][0] | observed[0][1]
    if any((ok | bad) != names for ok, bad in observed):
        return "incomplete", 0, []
    clean = set.intersection(*(ok for ok, bad in observed[:6]))
    new = sorted(clean & observed[6][1])
    if new:
        result = "candidate"
    elif observed[6][1]:
        result = "failure also on controls"
    elif len(clean) < expected:
        result = "earlier failure only"
    else:
        result = "all pass"
    return result, len(clean), new


def verify(raw, directory=OUT):
    base = saved()
    audit(base)
    by_id = {(p,n): tag for p, tag, ns in BATCHES for n in ns}
    slots, groups = [], []
    for p, tag, ns in BATCHES:
        assert raw[tag]["Source"] == base[p]["screen"]["Source"]
        allowed = {k for n in ns for k in base[p]["runs"]["Groups"][n-1]["Cells"]}
        assert raw[tag]["Checks"].keys() <= allowed
        for n in ns:
            key = f"{p}-{n}"
            assert digest((directory / (key+".go.txt")).read_bytes()) == raw[key]["test"]
            assert set(raw[key]["diff"]) == set("ABC")
    pilot = raw.get("pilot")
    if pilot is not None:
        assert pilot.keys() == raw["pairtags"]["Checks"].keys()
    for k, current in raw["pairtags"]["Checks"].items():
        if pilot is not None:
            v = pilot[k]
            assert v["Generated"] == digest((directory/"fiber-pilot.go.txt").read_bytes())
            for attr in ("Status","Cases","Failures","Tree","Function"):
                assert v.get(attr) == current.get(attr)
        tags = current["Observations"]
        assert len(tags) == 12
        for name, data in tags.items():
            plain, encoded, size, compressed = data.split()
            assert int(size) > int(compressed) > 0 and plain == '"queue"'
            assert (plain == encoded) == (name in current.get("Failures", []))
    for p, model in base.items():
        if not model["runs"]:
            continue
        for item in model["runs"]["Groups"]:
            n = item["Group"]
            tag = by_id.get((p,n))
            key = f"{p}-{n}"
            results = []
            for which, cell in zip(STATES, item["Cells"], strict=True):
                prev = model["runs"]["Checks"][cell]
                v = raw[tag]["Checks"].get(cell) if tag else None
                results.append(v)
                if v:
                    assert v["Generated"] == raw[key]["test"]
                    assert v["Tree"]+" "+v["Function"] == cell
                    assert v["Suite"]["Pattern"] == "^TestQueueTarget$"
                    assert 0 <= v["Covered"] <= v["Blocks"]
                val = v or {}
                slots.append(dict(group=key, cell=which, tree=prev["Tree"],
                    status=val.get("Status", "no-result"), issue=val.get("Issue",""),
                    passed=len(val.get("Cases", [])), failed=len(val.get("Failures", [])),
                    hit=val.get("Covered",""), blocks=val.get("Blocks",""),
                    original_hit=prev["Covered"] if prev["Blocks"] else "",
                    example=val.get("Observations",{}).get(EXAMPLE,"")))
            expected = SIZES[p][n-1]
            result, eligible, new = compare(results, expected)
            joint = results[6] or {}
            span = set(joint.get("HitLines", []))
            overlap = "".join(a for a in "ABC" if tag and span.intersection(raw[key]["diff"][a]))
            groups.append(dict(group=key, function=prev["Function"], expected=expected if tag else "",
                **{s:r["status"] for s,r in zip(STATES, slots[-7:])}, result=result,
                clean_controls=eligible, joint_only=len(new), new_cases=";".join(new),
                hit=joint.get("Covered",""),blocks=joint.get("Blocks",""), diff_span_overlap=overlap,
                source=raw[key]["test"] if tag else ""))
    assert len(slots)==119 and len(groups)==17
    return groups, slots


def tables(raw, directory=OUT):
    groups, slots = verify(raw, directory)
    print("Groups", Counter(r["result"] for r in groups))
    print("Slots", Counter(r["status"] for r in slots))
    print("Clean case comparisons", sum(r["clean_controls"] for r in groups),
          "candidates", sum(r["joint_only"] for r in groups))
    for name, rows in (("groups", groups), ("cells", slots)):
        with (directory/(name+".csv")).open("w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not use -O: this audit needs assertions.")
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    path = OUT/"observations.json"
    if args.cache:
        data = collect(args.cache, OUT)
        verify(data)
        path.write_text(json.dumps(data,indent=2,sort_keys=True)+"\n",encoding="utf8")
    tables(load(path))
