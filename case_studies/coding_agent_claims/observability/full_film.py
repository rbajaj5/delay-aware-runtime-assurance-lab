"""Narrated data replay. No injected edits or inferred results."""
import argparse
from functools import lru_cache
from pathlib import Path
import git_film as d
from full_report import LABELS, ROOT, FULL, read, report

art, film = d.art, d.film
text, rect, line, dot, banner = d.text, d.rect, d.line, d.dot, d.banner
INK, BLUE, TEAL, RED, GRAY = art.INK, art.BLUE, art.TEAL, art.RED, art.GRAY
WHITE, ICE, MINT, GOLD, PINK = art.WHITE, art.ICE, art.MINT, art.GOLD, art.PINK
TITLE = "Three coding agents | What did pairwise tests miss in 339 Go triples?"
CUES = [
    ("trace", 0, "Three coding agents combine their work. Git accepts the merge. | Then a test fails. Did it take all three edits to break it?"),
    ("trace", 1, "Watch the scan test. It fails when we combine A and C. | It fails with B and C, too."),
    ("trace", 2, "In fact, C fails on its own. A pairwise test would have | caught this problem before the third edit reached the queue."),
    ("method", 0, "Last time we tested twelve groups. This time we tested | all three hundred and thirty-nine, without planting a bug."),
    ("method", 1, "Four public Go projects supplied real commits. | We chose the combinations. These are not recorded agent sessions."),
    ("lanes", 0, "Three Go routines replayed each group. Each worker picked | a different last arrival and merged it into the waiting pair."),
    ("lanes", 1, "All three orders produced identical files within every group. | So we only had to test one final tree per group."),
    ("method", 2, "We ran the project's own root package tests. | The same tree can occur in several groups, so we reused exact matches."),
    ("matrix", 0, "Here is one mark per group. A hundred and seventeen | combined packages failed. At first that sounds alarming."),
    ("matrix", 1, "Now highlight the groups with three passing pairs. | None of those final packages failed."),
    ("matrix", 2, "Requiring the individual commits to pass as well leaves | two hundred and twelve groups. Again, no new failures."),
    ("pflag", 0, "Where did the other nine go? In the flag library, | nine groups reused one failing tree."),
    ("pflag", 1, "Every pair passed, and so did the full merge. | A failure on one branch does not always survive integration."),
    ("legacy", 0, "One library deserves a closer look. All the Cobra groups | failed before the last merge. Were we testing the test runner?"),
    ("legacy", 1, "Some old commands can read test flags as user input. | Launching the same suites without arguments cleared twenty groups."),
    ("legacy", 2, "For the older groups we also tried a flag library from April | of the same year. All one hundred and five groups now passed."),
    ("result", 0, "That took us from two hundred and twenty-one to three hundred | and twenty-six groups with passing pairs. None broke at three."),
    ("result", 1, "That does not prove pairwise tests are enough. | Groups share commits, and the tests can miss bugs."),
    ("result", 2, "For a live queue, test the exact tree you intend to publish. | If the base moves, rebuild the candidate and check again."),
]


@lru_cache(None)
def evidence():
    primary, groups = report()
    plain, _ = report(mode="plain")
    era, _ = report(mode="era")
    for totals in (primary, plain, era):
        s = totals[-1]
        assert s["groups"] == 339 and not s["incomplete"]
        assert not (s["pair_green_joint_fail"] or s["joint_only"] or s["new_names"])
    s = primary[-1]
    assert (s["pair_green"], s["all_pass"], s["joint_fail"], s["unique_trees"]) == (221, 212, 117, 567)
    assert (primary[3]["all_pass"], plain[3]["all_pass"]) == (0, 20)
    assert era[3]['all_pass'] == 105 and era[-1]['pair_green'] == 326
    sample = next(r for r in groups if r["project"] == "uuid" and r["group"] == 3)
    assert [k for k in LABELS if sample[k] == "failed"] == ["C", "AC", "BC", "ABC"]
    raw = read(ROOT / "uuid.json")[2]
    log = read(FULL / "uuid.json")
    refs = [log["Tips"][k] for k in raw["Tips"]] + [p["Tree"] for p in raw["Pairs"]] + [sample["joint_tree"]]
    assert all(log["Checks"][refs[i]].get("Problems") == ["TestScan"] for i in (2, 4, 5, 6))
    flags = [r for r in groups if r["project"] == "pflag" and r["result"] != "all_pass"]
    assert len(flags) == 9 and all(r["ABC"] == "pass" for r in flags) and flags[0]["C"] == "failed"
    return primary, groups, sample, raw, plain, era


def title(name, section):
    text(65, 54, "THREE CODING AGENTS     /     "+section, 26, BLUE, "b")
    text(1855, 54, "GO + GIT     /     RAVI BAJAJ", 26, GRAY, "b", "rm")
    line(65, 97, 1855, 97, width=2)
    text(65, 167, name, 56, INK, "h", width=1775)


def subsets(row, depth):
    positions = {"A": (284, 293), "B": (284, 426), "C": (284, 559),
                 "AB": (926, 293), "AC": (926, 426), "BC": (926, 559),
                 "ABC": (1590, 426)}
    for key, (x, y) in positions.items():
        for other, (x2, y2) in positions.items():
            if len(other) == len(key)+1 and set(key) <= set(other):
                line(x+186, y, x2-186, y2, color=art.BORDER, width=5)
    for key, (x, y) in positions.items():
        hidden = len(key) < 3-depth
        bad = row[key] == "failed"
        fg, bg = (GRAY, WHITE) if hidden else (RED, PINK) if bad else (TEAL, MINT)
        rect(x-188, y-46, 376, 92, bg, 9, art.BORDER if hidden else fg, 2)
        text(x-152, y, key, 39, INK, "h")
        text(x+151, y, "?" if hidden else "FAIL" if bad else "PASS", 36, fg, "b", "rm")


def trace(k, t):
    title(["The merge failed. Did it take all three edits?", "Two pairs already failed.", "One commit already failed."][k], "GOOGLE / UUID     03")
    row = evidence()[2]
    subsets(row, k)
    banner("google/uuid    /    TestScan    /    "+row["joint_tree"][:10],
           ["Git merged the files cleanly. The root package did not pass.",
            "AB passed. AC and BC both failed TestScan.",
            "C = 6a70b0ec. The same test failed on C, AC, BC and ABC."][k], True)


def method(k, t):
    title(["From 12 groups to the full 339", "Four projects supplied eligible triples", "Seven tests of compatibility per group"][k], "SAMPLE")
    if k == 2:
        for j, (big, label) in enumerate([("339", "groups"), ("2,373", "subset results"), ("567", "distinct trees")]):
            x = 65+608*j
            rect(x, 270, 570, 305, WHITE, 9, art.BORDER)
            text(x+285, 385, big, 98, BLUE if j < 2 else TEAL, "h", "mm")
            text(x+285, 506, label, 37, GRAY, "b", "mm")
        banner("GO TEST    /    ROOT PACKAGE ONLY    /    VET OFF", "One fresh run per distinct project and tree. No missing package results.")
        return
    for j, r in enumerate(evidence()[0][:-1]):
        y = 279+j*103
        text(72, y, ["spf13/pflag", "google/uuid", "gorilla/mux", "spf13/cobra"][j], 38, INK, "b")
        rect(516, y-24, 1180, 48, art.BORDER, 6)
        rect(516, y-24, max(1, 1180*r["groups"]/205*art.smooth(t*2.5) if not k else 1180*r["groups"]/205), 48, BLUE, 6)
        text(1830, y, str(r["groups"]), 41, INK, "h", "rm")
    banner("PUBLIC GIT HISTORY    /    NO INJECTED EDITS", ["Same frozen commit combinations as the original screen.",
            "No tip contains another. Two more projects had no qualifying triples."][k])


def lanes(k, t):
    title("Which edit arrives last?" if not k else "Three merge orders, one tree per group", "PARALLEL REPLAY")
    raw = evidence()[3]
    for j, (pair, last) in enumerate([("AB", "C"), ("AC", "B"), ("BC", "A")]):
        y = 290+j*129
        art.label(71, y, "GOROUTINE "+str(j+1), BLUE, ICE, 243)
        line(337, y, 1760, y, width=5)
        for x, tag, value in [(386, pair, raw["Pairs"][j]["Tree"]), (905, "+ "+last, raw["Tips"]["ABC".index(last)]),
                              (1424, "ABC", raw["Joint"][j]["Tree"])]:
            if not k and x > 1400:
                continue
            rect(x, y-46, 420, 92, WHITE, 10, art.BORDER)
            text(x+27, y, tag, 35, TEAL if x > 1400 else BLUE, "h")
            text(x+384, y, value[:10], 32, INK, "c", "rm")
        dot(337+1450*art.smooth(t*1.6-j*.15), y+51, 8, TEAL)
    banner("UUID    /    GROUP 03    /    TREE + COMMIT = FINAL TREE",
           "1,017 merge attempts. All three orders agreed in every group." if k else "Each intermediate pair retains both parents. No edits are injected.")


def matrix(k, t):
    title(["117 combined packages failed.", "Which failures did pair checks miss?", "What if every smaller set has to pass?"][k], "PRIMARY RUN")
    rows = evidence()[1]
    for i, r in enumerate(rows):
        selected = (r["ABC"] == "failed" if k == 0 else
                    all(r[n] == "pass" for n in LABELS[3:6]) if k == 1 else r["result"] == "all_pass")
        x, y = 92+36*(i % 31), 249+36*(i//31)
        color = RED if not k else TEAL if k == 1 else BLUE
        rect(x, y, 27, 27, color if selected else art.BORDER, 4)
    text(1536, 346, ["117", "221", "212"][k], 120, color, "h", "mm")
    text(1536, 447, ["ABC failed", "all pairs passed", "six checks passed"][k], 40, INK, "b", "mm")
    text(1536, 533, ["out of 339 groups", "0 failed at ABC", "0 failed at ABC"][k], 33, GRAY, "b", "mm")
    banner("ONE SQUARE PER TRIPLE    /    FIXED ORDER ACROSS VIEWS", [
        "105 in cobra. 12 in uuid. All 117 had at least one failing pair.",
        "Pair tests would admit 221 groups. The full check would block none of them.",
        "A, B, C, AB, AC and BC all passed. Every corresponding ABC also passed."][k], not k)


def pflag(k, t):
    title("Why are there nine fewer groups?" if not k else "A failing branch can merge cleanly.", "PFLAG    194")
    subsets(next(r for r in evidence()[1] if r["project"] == "pflag" and r["group"] == 194), 2)
    banner("spf13/pflag    /    TestPrintDefaults    /    3f939ad5",
           "One failing input tree appears in nine triples." if not k else "The failure did not appear in any of their pairs or final trees.")


def legacy(k, t):
    title("The test environment changes the answer.", "COBRA    /    COMPATIBILITY")
    primary, _, _, _, plain, era = evidence()
    for j, table in enumerate([primary, plain, era]):
        y = 287+j*125
        if j > k:
            continue
        n = table[3]["all_pass"]
        text(75, y, ["Standard test flags", "No arguments", "No arguments + era pin"][j], 36, INK, "b")
        rect(596, y-30, 966, 60, art.BORDER, 6)
        if n:
            rect(596, y-30, 966*n/105, 60, TEAL, 6)
        text(1840, y, f"{n} / 105", 40, INK, "h", "rm")
    banner("COBRA TRIPLES WITH ALL SEVEN RESULTS PASSING", [
        "The primary Windows run used the October 2015 flag library.",
        "Compile the same tests. Start each binary with no command-line flags.",
        "85 spring groups use April pflag. The 20 later groups keep October pflag."][k])


def result(k, t):
    title(["Did any passing set of pairs break at three?", "A passing suite is limited evidence.", "Test the tree that would actually ship."][k], "QUEUE DECISION")
    primary, _, _, _, plain, era = evidence()
    if k < 2:
        for j, table in enumerate([primary, plain, era]):
            y = 290+j*126
            rect(65, y-49, 1790, 99, WHITE, 8, art.BORDER)
            text(99, y, ["Primary run", "No Cobra arguments", "Era-matched flag library"][j], 36, INK, "b")
            text(919, y, f'{table[-1]["pair_green"]} passed all pairs', 37, BLUE, "b")
            text(1805, y, "0 new failures", 37, TEAL, "b", "rm")
        banner("SAME 339 GROUPS    /    THREE ENVIRONMENTS", "224 distinct final Git trees. One race test was skipped throughout uuid." if k else
               "The joint check blocked no additional group after all pair tests passed.")
    else:
        for j, (name, action) in enumerate([("1    Assemble", "Combine the waiting edits with the current base."),
                                            ("2    Test", "Run the suite on that exact candidate."),
                                            ("3    Before publishing", "Check the base again. If it moved, retry.")]):
            y = 290+j*126
            text(76, y, name, 38, BLUE, "b")
            text(700, y, action, 39, INK, "b", width=1110)
            line(75, y+60, 1845, y+60, width=2)
        banner("ENGINEERING GUIDANCE    /    NOT A MEASURED ADVANTAGE", "Testing the same tree in ordinary merge-queue CI gives the same evidence.")


SCENES = {f.__name__: f for f in (trace, method, lanes, matrix, pflag, legacy, result)}


@lru_cache(maxsize=2)
def still(i):
    scene, k, words = CUES[i]
    im = art.canvas()
    SCENES[scene](k, 1)
    art.footer(words)
    return im


def frame(i, t, progress):
    scene, k, words = CUES[i]
    if scene == "lanes" or (scene == "method" and not k):
        im = art.canvas()
        SCENES[scene](k, t)
        art.footer(words)
    else:
        im = art.canvas(still(i).copy())
    rect(0, 1072, 1920*progress, 8, art.AQUA)
    return im


def poster():
    im = art.canvas()
    title("What did pairwise tests miss?", "339 GO TRIPLES    /    NO INJECTED EDITS")
    subsets(evidence()[2], 0)
    banner("THREE CODING AGENTS    /    REAL COMMITS, REPLAYED TOGETHER", "117 final packages failed. How many of those failures were new?")
    return im


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--voice", type=Path)
    mode.add_argument("--preview", action="store_true")
    mode.add_argument("--render", action="store_true")
    args = parser.parse_args()
    evidence()
    art.CACHE = film.CACHE
    film.CACHE.mkdir(exist_ok=True)
    art.CUES = CUES
    if args.voice:
        art.synthesize(args.voice)
    else:
        film.render_movie(args.preview, CUES, frame, poster, TITLE)
