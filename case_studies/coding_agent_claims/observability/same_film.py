"""Visual replay of measured Go results. No invented edit, failed test or timing."""
import argparse
from functools import lru_cache
from pathlib import Path

from full_film import art, film, text, rect, line, dot, banner, title
from full_film import INK, BLUE, TEAL, GRAY, WHITE, ICE, MINT, GOLD, RED, PINK
from same_report import STATES, audit, saved

TITLE = "Three edits to one Go function | When does a green check count?"
CUES = [
    ("code", 0, "Three coding agents edit the same function. | Would testing every pair catch a problem that needs all three?"),
    ("code", 1, "Here are three real branches of Fiber. One changes the | attachment name. Another changes how the file path is buffered."),
    ("code", 2, "The third adjusts a cache validator for compressed files. | They all touch the same method, but not the same lines."),
    ("mapview", 0, "We screened eleven public Go histories. Three hundred | and sixty-nine groups touched a common source file."),
    ("mapview", 1, "Only seventeen passed our stricter check. Each branch had | to change the same function body relative to both partners."),
    ("lanes", 0, "We treated the commits as queued proposals. Three goroutines | each picked a different last arrival."),
    ("lanes", 1, "For every group, all three orders merged cleanly and agreed | on the final tree. Now, does that tree pass its tests?"),
    ("omit", 0, "First, leave out one branch at a time. In every group, | dropping any branch changed the merged function itself."),
    ("results", 0, "Start with the three branches. These are real test runs, | not predictions from the history of the project."),
    ("results", 1, "Each pair passed. Notice the counts differ, because | the branches bring their own tests along with the code."),
    ("results", 2, "The queue check ran the proposed three-way merge. | All twenty-four tests passed. Nothing new to block here."),
    ("blocks", 0, "But did those tests exercise the function that changed? | In Fiber they reached forty-six of fifty-two instrumented blocks."),
    ("blocks", 1, "Now look at an older server constructor. The selected tests | passed, yet never entered the edited function."),
    ("blocks", 2, "Same green check. Very different evidence. | Coverage shows what ran, not whether every behavior was correct."),
    ("grid", 0, "Here is every group, including the ones we couldn't evaluate. | A missing dependency or a runtime abort is not a pass."),
    ("grid", 1, "The two amber groups passed every test we ran. | But the tests never called the shared constructor."),
    ("end", 0, "Nine groups passed throughout. Only seven reached the edited | function in every run. We found no new three-way failure."),
    ("end", 1, "For a live queue, check the proposed tree against the current | revision. When coverage is missing, request a targeted test."),
    ("end", 2, "These are recombinations of public commits, not recorded agent | sessions. This experiment cannot establish that pairs are enough."),
]


@lru_cache(None)
def facts():
    records = saved()
    screen, groups, cells = audit(records)
    assert len(screen) == 11 and sum(r["file_groups"] for r in screen) == 369 and len(groups) == 17
    assert all(g["changes_joint_body"] == "ABC" for g in groups)
    assert len({h[-1] for rec in records.values() for h in rec.get("body_sha256_AB_AC_BC_ABC", [])}) == 16
    assert sum(r["result"] == "all pass" for r in groups) == 9
    assert sum(r["all_hit"] and r["result"] == "all pass" for r in groups) == 7
    assert sum(r["pairs_pass"] for r in groups) == 9 and not any(r["result"] == "joint only" for r in groups)
    first = [r for r in cells if r["project"] == "gofiber/fiber" and r["group"] == 1]
    control = [r for r in cells if r["project"] == "etcd-io/etcd" and r["group"] == 3][-1]
    assert [r["passed"] for r in first] == [23, 23, 24, 23, 24, 24, 24]
    assert all(r["status"] == "pass" for r in [*first, control])
    assert (first[-1]["hit"], first[-1]["blocks"], control["hit"], control["blocks"]) == (46, 52, 0, 44)
    return groups, first, control, records["fiber"]["merges"][0]


def code(k, t):
    title("Three branches change the same Go method.", "FIBER    /    GROUP 01")
    rect(66, 240, 808, 385, INK, 10)
    text(109, 293, "res.go    /    method outline", 31, art.AQUA, "b")
    for j, s in enumerate(["func (r *DefaultRes) SendFile(...) {", "    prepare request path", "    serve file", "    update cache validator", "    handle attachment name", "}"]):
        y = 358 + 44*j
        text(111, y, s, 29, WHITE if j in (0, 5) else art.SKY, "c")
    for j, (desc, slot) in enumerate([("Attachment name", 4), ("Path buffer", 1), ("ETag for compression", 3)]):
        y = 294+135*j
        x = 1040
        visible = j < 2 and k >= 1 or k == 2
        if visible:
            y0 = 358+44*slot
            line(854, y0, x, y, color=BLUE, width=4)
            p = art.smooth(1.7*t)
            dot(854+(x-854)*p, y0+(y-y0)*p, 8, BLUE)
        rect(x, y-49, 815, 100, WHITE, 8, art.BORDER)
        text(x+28, y, "ABC"[j], 39, BLUE, "h")
        text(x+100, y, facts()[3]["Tips"][j][:8], 30, GRAY, "c")
        text(x+310, y, desc if visible else "Edit queued", 33, INK, "b")
    banner("FIBER    /    SendFile    /    SCHEMATIC, NOT SOURCE CODE", "All three edit the same function. Do their changes interact?")


def mapview(k, t):
    title("Same file or same function?", "PUBLIC HISTORY")
    for j, (n, label) in enumerate([("11", "repositories"), ("369", "same-file groups"), ("17", "same-function groups")]):
        x = 65+608*j
        rect(x, 244, 566, 320, WHITE, 10, art.BORDER)
        text(x+283, 367, n if j<2 or k else "?", 104, TEAL if j==2 else BLUE, "h", "mm")
        text(x+283, 490, label, 35, INK, "b", "mm")
    banner("GO PARSER    /    FILE + RECEIVER + FUNCTION NAME",
           "Prometheus  9       etcd  5       Fiber  2       json-iterator  1" if k else
           "Each group has three Git tips. No tip already contains another.")


def lanes(k, t):
    title("Which branch arrives last?", "GOROUTINES    /    FIBER 01")
    r = facts()[3]
    for j, (pair, last) in enumerate([("AB", "C"), ("AC", "B"), ("BC", "A")]):
        y = 293+j*126
        art.label(72, y, "WORKER "+str(j+1), BLUE, ICE, 219)
        line(314, y, 1760, y, width=6)
        for x, tag, value in [(352, pair, r["Pairs"][j]["Tree"]), (888, "+ "+last, r["Tips"]["ABC".index(last)]),
                              (1424, "ABC", r["Joint"][j]["Tree"])]:
            if not k and x > 1400:
                continue
            rect(x, y-45, 420, 90, WHITE, 8, art.BORDER)
            text(x+26, y, tag, 35, TEAL if x>1400 else BLUE, "h")
            text(x+388, y, value[:10], 32, INK, "c", "rm")
        dot(322+1450*art.smooth(t*1.5-j*.17), y+52, 8, TEAL)
    banner("GIT MERGE-TREE    /    THREE CHOICES OF LAST ARRIVAL", "51 final merge attempts. No text conflict or order disagreement." if k else
           "Each worker starts from a different pair and adds the third branch.")


def omit(k, t):
    title("Does every branch change the final function?", "FIBER    /    SendFile")
    hashes = saved()["fiber"]["body_sha256_AB_AC_BC_ABC"][0]
    for j, (label, value) in enumerate(zip(["AB", "AC", "BC", "ABC"], hashes)):
        x = 66 + j*452
        rect(x, 252, 430, 331, MINT if j==3 else WHITE, 8, art.BORDER)
        text(x+215, 334, label, 60, TEAL if j==3 else BLUE, "h", "mm")
        text(x+215, 426, value[:12], 38, INK, "c", "mm")
        text(x+215, 512, ["Without C", "Without B", "Without A", "Final body"][j], 34, GRAY, "b", "mm")
    banner("FORMATTED FUNCTION BODY    /    FIRST 12 DIGITS OF SHA-256",
           "All 51 comparisons differ. The 17 triples include 16 distinct final bodies.")


def results(k, t):
    title(["First, test each proposal.", "Every pair passes.", "The combined tree passes, too."][k], "FIBER    /    SendFile")
    for j, label in enumerate(["SINGLE BRANCH", "PAIR", "JOINT"]):
        x = 66+j*606
        text(x, 260, label, 25, GRAY, "b")
        for n, v in enumerate(facts()[1][j*3:j*3+3]):
            y = 342+n*117
            rect(x, y-48, 566, 96, MINT if j <= k else WHITE, 8, art.BORDER)
            text(x+28, y, v["cell"], 37, INK, "h")
            text(x+533, y, str(v["passed"])+" passed" if j <= k else "?", 35, TEAL if j <= k else GRAY, "b", "rm")
    banner("ACTUAL GO TESTS    /    TOP-LEVEL TEST COUNTS", "23 passing test names in common across all seven snapshots." if k==2 else
           "Each branch includes its own upstream test files.")


def blocks(k, t):
    title("Did the edited code actually run?", "FUNCTION COVERAGE")
    for j, (label, v) in enumerate([("Fiber  /  SendFile", facts()[1][-1]), ("etcd  /  NewServer", facts()[2])]):
        if j > k:
            continue
        y = 311+208*j
        text(69, y, label, 38, INK, "h")
        art.label(70, y+72, "TESTS PASS", TEAL, MINT, 211)
        for i in range(v["blocks"]):
            x0, y0 = 565+(i%26)*36, y-7+(i//26)*43
            hit = i<v["hit"]*art.smooth(3*t) if j==k else i<v["hit"]
            rect(x0,y0,29,35,TEAL if hit else art.BORDER,4)
        text(1845, y+32, f'{v["hit"]} / {v["blocks"]}', 53, INK, "h", "rm")
    banner("JOINT TREE    /    ONE MARK PER INSTRUMENTED BLOCK, SORTED BY HIT", "The suite passed but never entered the constructor." if k else
           "Six instrumented blocks in SendFile were not reached.")


def grid(k, t):
    title(["All 17 groups, including incomplete tests", "Passing does not establish coverage."][k], "ALL THREE BRANCHES")
    rows = facts()[0]
    legend = [("Reached", TEAL, MINT), ("Not reached", art.AMBER, GOLD), ("Incomplete", GRAY, art.BORDER), ("Failed", RED, PINK)]
    for i, project in enumerate(["prometheus/prometheus", "etcd-io/etcd", "gofiber/fiber", "json-iterator/go"]):
        y = 267+97*i
        text(66, y, project, 34, INK, "b")
        for j, r in enumerate(row for row in rows if row["project"] == project):
            x = 592+j*136
            n = 2 if r["result"]=="incomplete" else 3 if r["result"]!="all pass" else int(k and not r["all_hit"])
            tag, fg, bg = legend[n]
            rect(x, y-36, 114, 72, bg, 7)
            text(x+57, y, f'{j+1:02}', 32, fg, "h", "mm")
    for i, (tag, fg, bg) in enumerate(legend):
        if not k and i==1:
            continue
        x = 70+450*i
        rect(x, 622, 30, 30, bg, 3)
        text(x+48, 636, tag if k or i>1 else ["All pass", ""][i], 28, fg, "b")
    banner("ONE NUMBERED TILE PER TRIPLE", "Reached = the selected tests hit the shared body in every snapshot." if k else
           "Nine complete groups. Eight incomplete, including builds outside the run budget.")


def end(k, t):
    groups = facts()[0]
    n = sum(r["result"]=="all pass" and r["all_hit"] for r in groups)
    ok = sum(r["result"]=="all pass" for r in groups)
    title(["What did the joint test catch?", "What should a queue-aware check do?", "No new conflict is not a guarantee."][k], "DECISION")
    if k != 1:
        for i, (num, label) in enumerate([(str(ok), "Passed all seven"), (str(n), "Also reached the body"), ("0", "Triple-only failures")]):
            x = 65+i*607
            rect(x, 256, 570, 319, WHITE, 7, art.BORDER)
            text(x+285, 378, num, 111, BLUE if i<2 else TEAL, "h", "mm")
            text(x+285, 508, label, 36, INK, "b", "mm")
        banner("OBSERVED TEST OUTCOMES    /    NO INJECTED BUG", "Not a failure rate for production agents. No advantage over testing the same tree in CI." if k else
               "No tested final tree failed after all three pairs passed.")
        return
    for i, (name, detail) in enumerate([("Build", "Combine waiting edits with the current base."),
                                         ("Measure", "Did the tests exercise the shared function?"),
                                         ("Decide", "Check the revision again before publication.")]):
        y = 302+i*125
        text(75, y, f"0{i+1}    "+name, 40, BLUE, "h")
        text(609, y, detail, 40, INK, "b", width=1220)
        line(75, y+57, 1845, y+57, width=2)
    banner("ENGINEERING GUIDANCE    /    NOT A MEASURED POLICY GAIN", "No coverage? Ask for a focused test. A moved base needs a new candidate.")


SCENES = {f.__name__: f for f in (code, mapview, lanes, omit, results, blocks, grid, end)}


@lru_cache(maxsize=2)
def still(i):
    name, k, words = CUES[i]
    im = art.canvas()
    SCENES[name](k, 1)
    art.footer(words)
    return im


def frame(i, t, progress):
    name, k, words = CUES[i]
    if name in ("code", "lanes", "blocks"):
        im = art.canvas()
        SCENES[name](k, t)
        art.footer(words)
    else:
        im = art.canvas(still(i).copy())
    rect(0, 1072, 1920*progress, 8, art.AQUA)
    return im


def poster():
    im = art.canvas()
    blocks(2, 1)
    rect(0, 0, 1920, 211, art.PAPER)
    title("Two passing suites. Which one tested the edit?", "GO    /    11 REPOSITORIES")
    return im


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--voice", type=Path)
    mode.add_argument("--preview", action="store_true")
    mode.add_argument("--render", action="store_true")
    args = parser.parse_args()
    facts()
    art.CACHE = film.CACHE
    film.CACHE.mkdir(exist_ok=True)
    art.CUES = CUES
    if args.voice:
        art.synthesize(args.voice)
    else:
        film.render_movie(args.preview, CUES, frame, poster, TITLE)
