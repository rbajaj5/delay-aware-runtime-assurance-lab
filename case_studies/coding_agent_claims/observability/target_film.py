"""Narrate the named Go checks and actual HTTP observations in targeted/."""
import argparse
from functools import lru_cache
from pathlib import Path

from full_film import art, film, text, rect, line, banner, title
from full_film import INK, BLUE, TEAL, GRAY, WHITE, ICE, MINT, RED, PINK
from target_report import OUT, verify, load

TITLE = "Three edits, one function | What the generated Go tests caught"
CUES = [
    ("tags", 0, "One file, two requests. One response is plain text. | The other is compressed. Look at the two labels on the right."),
    ("tags", 1, "The same strong tag says these bytes are identical. | They clearly aren't. Did three edits together cause this?"),
    ("design", 0, "We replayed public Go commits as queued edits. | Each group has three branches that changed the same function."),
    ("design", 1, "Go routines built the merges in different orders. | We tested the individual branches, the pairs, and the final tree."),
    ("design", 2, "For a three way conflict, the very same test must pass | on all six simpler versions, then fail on the combined version."),
    ("generate", 0, "The queue looks up the edited function in the Go syntax tree. | We wrote rules for how specific functions should behave."),
    ("generate", 1, "For Fiber's file server, the generator crossed six file names | with four yes or no choices. That's ninety six tests per tree."),
    ("grid", 0, "Here's one real group. The project's selected tests passed | on every version. Now try our focused tests."),
    ("grid", 1, "Twelve cases failed on A alone, B alone, and their pair. | All twelve requested an entire compressed file with a preset tag."),
    ("tags", 2, "Here is that pair again. After decompression the text matches. | But the bytes sent over the wire are different."),
    ("tags", 3, "Now include branch C. That little W marks a weak tag. | The server no longer promises identical bytes."),
    ("grid", 2, "Every version with C passed. The targeted test exposed | historical behavior, but the pair already showed it."),
    ("reach", 0, "What about functions the old tests never called? | Look at these two versions of a server constructor."),
    ("reach", 1, "Testing invalid configurations reached both constructors. | In Fiber we caught the problem while covering fewer blocks."),
    ("score", 0, "Only seven of seventeen groups had complete comparisons. | Missing builds, interrupted runs, and untested groups stay unknown."),
    ("score", 1, "Four hundred and twenty cases passed all six controls. | Not one failed only on the triple. These cases aren't independent."),
    ("score", 2, "The useful change here was what we tested. | The queue tells us which edits to combine, not what's correct."),
]


@lru_cache(None)
def facts():
    rows, cells = verify(load(OUT/"observations.json"))
    s = {r["group"]: r for r in rows}
    f = [v for v in cells if v["group"] == "fiber-1"]
    assert [v["passed"] for v in f] == [84,84,96,84,96,96,96]
    assert [v["example"] for v in f] == [
        ('"queue" "queue"' if i in (0,1,3) else '"queue" W/"queue"')+" 7680 69"
        for i in range(7)]
    assert len(s)==17 and sum(v["result"]!="incomplete" for v in rows)==7
    assert sum(v["clean_controls"] for v in rows)==420 and not any(v["joint_only"] for v in rows)
    assert sum(v["result"]=="all pass" for v in rows)==5
    assert sum(int(v["expected"]) for v in rows if v["result"]!="incomplete")==444
    orig = load(OUT.parent/"same-function/fiber.json")["runs"]
    assert all(orig["Checks"][key]["Status"]=="pass" for key in orig["Groups"][0]["Cells"])
    by_name = {r["group"]:r for r in cells if r["cell"]=="ABC"}
    assert [by_name[g]["original_hit"] for g in ("etcd-3","etcd-4","fiber-1")]==[0,0,46]
    return f, by_name


def tags(k, t):
    row = facts()[0][6 if k==3 else 3]
    a,b,n,m = row["example"].split()
    title("One file. Two different byte sequences.", "FIBER    /    SendFile    /    "+row["cell"])
    for x,label in [(98,"REQUEST"),(617,"RESPONSE SIZE"),(1425,"ETag")]:
        text(x,265,label,27,GRAY,"b")
    for i,(method,size,tag) in enumerate([("Plain text",n,a),("Gzip",m,b)]):
        y=368+i*165
        rect(65,y-69,1790,138,WHITE,8,art.BORDER)
        text(98,y,method,44,INK,"h")
        text(620,y-18,f"{int(size):,} bytes",37,INK,"b")
        rect(620,y+21,651,14,ICE,3)
        rect(620,y+21,651*int(size)/int(n),14,TEAL if i else BLUE,3)
        color = BLUE if k==0 else TEAL if k==3 else RED
        rect(1370,y-49,434,98,ICE if k==0 else MINT if k==3 else PINK,7)
        text(1587,y,tag,48,color,"c","mm")
    banner(["GET    /    queue.txt     +     PRESET APPLICATION TAG","AB    /    SAME STRONG TAG","AB    /    SAME CONTENT AFTER DECODING","ABC    /    BRANCH C WEAKENS THE GZIP TAG"][k],
           ["What does the server tell a cache about these two responses?",
            "A strong validator must distinguish the encoded representations.",
            "Equal decoded text does not imply equal bytes on the wire.",
            'The W/ prefix allows equivalent content without claiming byte equality.'][k], k in (1,2))


def design(k,t):
    title("Which edits does a failure need?", "EXPERIMENT    /    PUBLIC GO HISTORIES")
    for j,(name,labels) in enumerate([("Individual branches",["A","B","C"]),("Pairs",["AB","AC","BC"]),("Queued merge",["ABC"])]):
        x=65+j*608
        active = j<=k or k==1 and t>0.3
        rect(x,249,574,357,WHITE,9,art.BORDER)
        text(x+287,317,name,38,INK if active else GRAY,"b","mm")
        for i,label in enumerate(labels):
            cx=x+287+(i-(len(labels)-1)/2)*164
            col=TEAL if k==2 and j<2 else BLUE if active else GRAY
            rect(cx-72,380,144,95,MINT if col==TEAL else ICE,8)
            text(cx,428,label,46,col,"h","mm")
        note = (["Must all pass","Must all pass","Must fail"][j] if k==2 else
                ["Three proposals","Leave one out","Test all three"][j])
        text(x+287,540,note,32,INK,"b","mm")
    banner(["17 GROUPS    /    NO FAULT INSERTED","GOROUTINES    /    THREE MERGE ORDERS","SEARCH RULE    /    NOT AN OBSERVED FAILURE"][k],
           ["Public branches stand in for coding agents. These are not recorded sessions.",
            "Each order produced the same final Git tree within its group.",
            "Compare the same named case across seven trees. Missing evidence stays unknown."][k])


def generate(k,t):
    title("What should a file server return?", "TEST GENERATION    /    FIBER")
    text(80,277,"(*DefaultRes).SendFile",43,BLUE,"c")
    items=[("6","File names"),("2","Encodings"),("2","Attachment"),("2","Byte range"),("2","Preset tag")]
    for i,(val,name) in enumerate(items):
        x=73+i*367
        active = k or t>i/7
        rect(x,345,302,217,ICE if active else WHITE,8,art.BORDER)
        text(x+151,419,val,65,BLUE if active else GRAY,"h","mm")
        text(x+151,508,name,30,INK,"b","mm")
        if i<4:
            text(x+334,448,"x",32,GRAY,"b","mm")
    banner("96 NAMED CASES PER TREE" if k else "HUMAN-WRITTEN RULE    /    GENERATED INPUTS",
           "Use one generated Go test file for A, B, C, every pair and ABC." if k else
           "Check the response bytes, then compare the tags on plain and compressed files.")


def grid(k,t):
    title("Did the third edit create the problem?", "FIBER    /    GROUP 1")
    for i,r in enumerate(facts()[0]):
        x=393+i*211
        text(x+96,291,r["cell"],40,INK,"h","mm")
        rect(x,351,192,97,MINT,7)
        text(x+96,400,"Pass",33,TEAL,"b","mm")
        if k and (k==2 or t>i/12):
            bad = bool(r["failed"])
            rect(x,477,192,114,PINK if bad else MINT,7)
            text(x+96,533,str(r["passed"])+"/96",35,RED if bad else TEAL,"b","mm")
    text(73,400,"Upstream",36,INK,"b")
    text(73,534,"Targeted",36,INK,"b")
    banner(["SELECTED UPSTREAM TESTS","TARGETED TESTS    /    CASES PASSED","RESULT    /    ALREADY VISIBLE ON AB"][k],
           ["The project's file-serving tests gave no warning on any of these snapshots.",
            "A, B and AB fail the same 12 cases. The combined tree passes all 96.",
            "No three-way regression here. Every tested tree containing C passed."][k])


def reach(k,t):
    title("Reaching a function is only the first step.", "COVERAGE    /    ABC TREES")
    text(75,266,"SHARED FUNCTION",26,GRAY,"b")
    for i,label in enumerate(["SELECTED UPSTREAM","TARGETED"]):
        text(741+i*571,266,label,26,BLUE if not i else TEAL,"b")
    for j,(name,g) in enumerate([("etcd  /  NewServer  (3)","etcd-3"),("etcd  /  NewServer  (4)","etcd-4"),("Fiber  /  SendFile","fiber-1")]):
        y=354+j*114
        v=facts()[1][g]
        text(75,y,name,38,INK,"b")
        for i,h in enumerate([v["original_hit"],v["hit"]]):
            x=741+i*571
            rect(x,y-9,307,18,ICE,4)
            if not i or k:
                if h:
                    rect(x,y-9,307*h/v["blocks"]*(min(1,t*2) if i else 1),18,TEAL if i else BLUE,4)
                text(x+340,y,str(h)+"/"+str(v["blocks"]),34,INK,"b")
        line(75,y+57,1840,y+57,width=2)
    banner("GO COVERAGE    /    BLOCKS REACHED IN THE FUNCTION",
           "Fewer blocks, stronger check: compare the actual HTTP tags." if k else
           "Both constructor suites passed without entering the changed function.")


def score(k,t):
    title(["How many comparisons were complete?","No failure appeared only on the triple.","What should the queue do next?"][k], "RESULTS    /    EXPLORATORY")
    metrics=[[("17","Branch triples"),("7","Complete"),("10","Inconclusive")],
             [("444","Group and case pairs"),("420","Six controls passed"),("0","Triple-only failures")],
             [("01","Pin the proposed tree"),("02","Check a specific rule"),("03","Retest if the base moves")]][k]
    for i,(val,label) in enumerate(metrics):
        x=65+607*i
        rect(x,257,573,323,WHITE,7,art.BORDER)
        text(x+286,376,val,100,BLUE if i!=1 else TEAL,"h","mm")
        text(x+286,506,label,35,INK,"b","mm",width=528)
    banner(["SEVEN COMPLETE GROUPS","TEST CASES ARE NOT INDEPENDENT TRIALS","ENGINEERING GUIDANCE    /    NOT A MEASURED POLICY GAIN"][k],
           ["Five passed throughout. Two Fiber groups had failures on simpler versions.",
            "Two Fiber groups share the final function body. This is not a production failure rate.",
            "A better test caught the issue. These results do not prove that pairs are enough."][k])


SCENES = {f.__name__: f for f in (tags, design, generate, grid, reach, score)}


@lru_cache(maxsize=2)
def still(i):
    name,k,words = CUES[i]
    im=art.canvas()
    SCENES[name](k,1)
    art.footer(words)
    return im


def frame(i,t,progress):
    name,k,words=CUES[i]
    if (name,k) in {("generate",0),("grid",1),("reach",1),("design",1)}:
        im=art.canvas()
        SCENES[name](k,t)
        art.footer(words)
    else:
        im=art.canvas(still(i).copy())
    rect(0,1072,1920*progress,8,art.AQUA)
    return im


def poster():
    im=art.canvas()
    tags(1,1)
    return im


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--voice",type=Path)
    mode.add_argument("--preview",action="store_true")
    mode.add_argument("--render",action="store_true")
    args=parser.parse_args()
    facts()
    art.CACHE=film.CACHE
    film.CACHE.mkdir(exist_ok=True)
    art.CUES=CUES
    if args.voice:
        art.synthesize(args.voice)
    else:
        film.render_movie(args.preview,CUES,frame,poster,TITLE)
