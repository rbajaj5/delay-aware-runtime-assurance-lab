"""Three-agent Git study. Reuse the lab's caption, narration and MP4 helpers."""
import argparse
from functools import lru_cache
from pathlib import Path
import git_film as d
from triple_report import records, count, control

art,film=d.art,d.film
text,rect,line,dot,banner=d.text,d.rect,d.line,d.dot,d.banner
INK,BLUE,TEAL,RED,GRAY=art.INK,art.BLUE,art.TEAL,art.RED,art.GRAY
WHITE,ICE,MINT,GOLD,PINK=art.WHITE,art.ICE,art.MINT,art.GOLD,art.PINK
TITLE="When every pair passes | Three coding agents in Go"
CUES=[
 ("cube",0,"Three coding agents. Every pair passes. | Can the third edit still break the program?"),
 ("cube",1,"We looked for that pattern in public Git histories. | Then we built one controlled example to test the monitor."),
 ("sample",0,"We screened six Go libraries. Four supplied groups of three | commits where no commit already contained another."),
 ("sample",1,"That gave us three hundred and thirty-nine triples. | The commits are real. The decision to combine them is ours."),
 ("orders",0,"Here are three commits from the flag library. | First, try each pair on its own."),
 ("orders",1,"Three goroutines then tried different queue orders. | Each worker took one pair and merged in the remaining branch."),
 ("orders",2,"All three orders produced the same tree. | That happened for every triple, with no new Git conflicts."),
 ("tests",0,"But a clean merge is not a passing program. | We selected twelve groups for executable tests, not all three hundred and thirty-nine."),
 ("tests",1,"Only five had complete, passing results at first. | A missing dependency and older test code blocked the rest."),
 ("tests",2,"We pinned the dependency and disabled a static check for the rerun. | Nine groups passed throughout. Three already failed in pairs."),
 ("tests",3,"So we found no failure unique to a triple in this sample. | Would the monitor detect one if we created it?"),
 ("flags",0,"This is our constructed control, using the real flag library. | Agent A registers a name with a dash. B uses an underscore."),
 ("flags",1,"Agent C makes those spellings equivalent. | It changes the rule for comparing names, not either registration."),
 ("flags",2,"A and B without C have distinct names. | The other two pairs each register just one name."),
 ("cube",2,"Every pair passed two hundred and twenty-one tests. | But put all three together, and the second registration fails."),
 ("cube",3,"Think of an eight cell tensor. Each switch includes one edit. | We measured the last cell by running the joint test."),
 ("queue",0,"Suppose A and B are already accepted. The pair checks | would let C through, publishing a broken combination."),
 ("queue",1,"The queue-aware check tests the proposed group before publishing. | It retains the first two edits and holds the third for review."),
 ("queue",2,"We tried all six arrival orders. The last edit waited in each. | These are six schedules of one example, not six discoveries."),
 ("end",0,"The control shows why a joint check can matter. | Our historical sample did not show how often that happens."),
 ("end",1,"Keep the revision check. Run tests on the proposed combined tree. | Use the tensor to record outcomes, not to guess missing ones."),
]


@lru_cache(None)
def evidence():
    table,suites=records()
    assert [x["triples"] for x in table]==[205,0,19,10,0,105]
    assert all(x["pair_clean"]==x["triples"] and not (x["third_conflict"] or x["order_disagreement"]) for x in table)
    assert count(suites,False)=={"incomplete":7,"all_green":5}
    assert count(suites,True)=={"earlier_failure":3,"all_green":9}
    data=control()
    assert all(data["States"][p]["Package"]["Passed"]==221 for p in ("AB","AC","BC"))
    assert "flag redefined" in data["States"]["ABC"]["Package"]["Problems"][0]
    return table,suites,data


def voice():
    art.CACHE=film.CACHE
    film.CACHE.mkdir(exist_ok=True)
    art.CUES=CUES


def title(name,control=False):
    text(65,55,"QUEUE-AWARE AGENTS    /    THREE-WAY COMPATIBILITY",26,BLUE,"b")
    text(1855,55,"GO + GIT     /     RAVI BAJAJ",26,GRAY,"b","rm")
    line(65,98,1855,98,width=2)
    text(65,166,name,56,INK,"h",width=1340)
    art.label(1445,163,"INJECTED CONTROL" if control else "HISTORICAL REPLAY",art.AMBER if control else BLUE,GOLD if control else ICE,409)


def cube(k):
    title(["Can all three break what every pair passed?","Two different questions","The full group fails one test.","Eight cells, one failed combination."][k],True)
    points={"base":(196,579),"A":(699,579),"B":(353,451),"AB":(856,451),
            "C":(196,390),"AC":(699,390),"BC":(353,262),"ABC":(856,262)}
    for name,(x,y) in points.items():
        for axis in "ABC":
            if axis not in name:
                other="".join(sorted(("" if name=="base" else name)+axis))
                line(x,y,*points[other],color=art.BORDER,width=6)
    for name,(x,y) in points.items():
        bad=name=="ABC"
        color=(RED if k>=2 else BLUE) if bad else TEAL
        rect(x-79,y-34,158,68,color,12)
        text(x,y,"?" if bad and k<2 else name,32,WHITE,"h","mm")
    for j,(a,b) in enumerate([("AB","221 passed"),("AC","221 passed"),("BC","221 passed"),("ABC","1 failed" if k>=2 else "unknown")]):
        y=260+j*100
        rect(1064,y-34,789,82,WHITE,8,art.BORDER)
        text(1106,y+6,a,36,INK,"h")
        text(1800,y+6,b,35,TEAL if j<3 else RED if k>=2 else BLUE,"b","rm")
    banner(["POSITIVE CONTROL    /    PFLAG","EVIDENCE BOUNDARY","TestJointRegistration    /    FAIL","T[A, B, C]    /    MEASURED TEST RESULT"][k],
           ["Three edits. Three passing pairs. One untested combination.",
            "Public commits measure the sample. Our injected case checks the monitor.",
            "lab flag redefined: log_level",
            "Each axis switches one edit on or off. Unknown is not a pass."][k],k==2)


def sample(k):
    title("Which histories have independent tips?" if not k else "339 groups of three historical commits")
    for j,r in enumerate(evidence()[0]):
        y=261+j*66
        n=r["triples"]
        text(75,y,r["project"],32,INK,"b")
        rect(648,y-17,1040,34,ICE,6)
        if n:rect(648,y-17,1040*n/205,34,BLUE,6)
        text(1830,y,str(n),36,INK,"h","rm")
    banner("ELIGIBILITY    /    ROOT GO IMPLEMENTATION CHANGES" if not k else "RECOMBINATIONS    /    NOT OBSERVED AGENT SESSIONS",
           "No tip is an ancestor of another. Two libraries supplied no triples." if not k else
           "Groups reuse commits. The 339 observations are not independent.")


def orders(k):
    title(["Start with all three pairs.","Choose the last arrival.","Same output, whichever agent goes last."][k])
    r=evidence()[1]["pflag","tests"][0]
    for i,(pair,last) in enumerate([("AB","C"),("AC","B"),("BC","A")]):
        y=292+i*126
        art.label(78,y,"WORKER "+str(i+1),BLUE,ICE,224)
        line(322,y,1730,y,color=art.BORDER,width=5)
        for x,head,item in [(408,pair,r["Pairs"][i]),(938,"+ "+last,r["Tips"]["ABC".index(last)]),(1435,"ABC",r["Joint"])]:
            if not k and x>410: continue
            rect(x,y-45,370,90,WHITE,10,art.BORDER)
            text(x+25,y,head,32,TEAL if x>1400 else BLUE,"h")
            text(x+350,y,item[:9],31,INK,"c","rm")
    banner("PFLAG    /    FIRST ELIGIBLE TRIPLE",[
        "A   7c071300          B   3ceee217          C   fcec00eb",
        "Each intermediate Git commit retains both parents.",
        "339 triples. 1,017 final merge attempts. No new conflicts or different trees."][k])


def tests(k):
    title(["Only 12 groups got executable checks.","Missing data is not a pass.","Rerun with compatibility settings.","No new failure at three agents."][k])
    suites=evidence()[1]
    for j,name in enumerate(["pflag","uuid","mux"]):
        y=293+125*j
        text(78,y,name,42,INK,"h")
        mode="compat" if k>=2 and j else "tests"
        for i,r in enumerate(suites[name,mode]):
            x=457+i*349
            v=[n["Status"] for n in r["Nodes"]]
            label,bg,fg=("Selected",ICE,BLUE) if not k else ("Incomplete",GOLD,art.AMBER) if "unavailable" in v else ("Earlier failure",PINK,RED) if "failed" in v else ("All passed",MINT,TEAL)
            rect(x,y-48,316,96,bg,10)
            text(x+158,y,label,33,fg,"b","mm")
    banner(["BOUNDED TEST SAMPLE","DEFAULT TOOLCHAIN","SENSITIVITY RUN    /    UUID AND MUX ONLY","HISTORICAL OUTCOME"][k],[
        "One cell per group. Three single tips, three pairs, one combined package.",
        "5 passed throughout. Vet diagnostics and a missing module blocked 7.",
        "Pinned gorilla/context for mux. Vet disabled for both legacy packages.",
        "9 passed throughout. In 3 groups, TestScan already failed before ABC."][k])


def flags(k):
    title(["Two spellings of a flag","One normalization rule","What happens in each pair?"][k],True)
    for i,(tag,line1,line2) in enumerate([("A","log-level","Register a name"),("B","log_level","Register a name"),("C","_  to  -","Normalize the spelling")]):
        x=65+i*609
        rect(x,259,567,300,WHITE,12,art.BORDER)
        art.label(x+38,323,"AGENT "+tag,BLUE,ICE,185)
        text(x+40,417,line1 if i<2 or k else "pending",50,INK,"c")
        text(x+40,505,line2,32,GRAY,"b")
    banner("PFLAG    /    INJECTED CHANGES",["Two names are distinct before normalization.",
           "Both registrations now resolve to the same key: log-level.",
           "AB: two names. AC and BC: one registration each."][k])


def queue(k):
    title(["What can the pair-only rule see?","Hold the third edit for review.","Who waits depends on arrival order."][k],True)
    if k<2:
        for j in range(k+1):
            y=330+185*j
            text(71,y,["Pair only","Full group"][j],40,INK,"h")
            for i,tag in enumerate("ABC"):
                x=570+155*i
                rect(x,y-57,124,114,GOLD if j and i==2 else ICE,10)
                text(x+62,y,tag,46,INK,"h","mm")
            text(1140,y,["ABC published: test fails","AB kept: C pending"][j],40,RED if not j else TEAL,"h")
    else:
        for j,r in enumerate(evidence()[2]["Queue"]):
            x=65+610*(j%3); y=246+176*(j//3)
            rect(x,y,566,155,WHITE,10,art.BORDER)
            text(x+35,y+51,"  >  ".join(r["Order"]),35,INK,"c")
            text(x+35,y+111,"Hold "+r["Pending"]+" for review",31,art.AMBER,"b")
    banner("DISPOSABLE GIT REFS    /    READ BACK AFTER DECISION",[
        "The pair-only rule promotes the failing tree.",
        "The last edit is still pending, not silently dropped.",
        "6 orders of the same three edits. One deferred edit in every order."][k],not k)


def end(k):
    title("What did we actually learn?")
    for i,(name,note,fg) in enumerate([("Public history","0 new text conflicts in 339 triples",BLUE),
        ("Executable sample","0 triple-only failures in 12 groups after reruns",TEAL),
        ("Injected example","1 failing group caught in all 6 arrival orders",art.AMBER)]):
        y=294+i*122
        rect(65,y-48,1790,100,WHITE,8,art.BORDER)
        text(100,y,name,37,fg,"b")
        text(688,y,note,38,INK,"b")
    banner("LIMITS" if not k else "QUEUE-AWARE PUBLICATION", "No measured advantage over testing the final merge in ordinary CI." if not k else
           "Check the combined tree and publish only against the expected revision.")


@lru_cache(maxsize=2)
def still(i):
    scene,k,words=CUES[i]
    im=art.canvas()
    globals()[scene](k)
    art.footer(words)
    return im


def frame(i,t,progress):
    im=art.canvas(still(i).copy())
    scene,k,_=CUES[i]
    if scene=="orders":
        for j in range(3):
            x=330+(1470 if k else 430)*art.smooth(min(1,t*1.5))
            dot(x,347+j*126,8,TEAL)
    elif scene=="flags" and k==1:
        line(713,453,713+315*art.smooth(t),453,color=BLUE,width=4)
    rect(0,1072,1920*progress,8,art.AQUA)
    return im


def poster():
    im=art.canvas()
    cube(0)
    rect(0,0,1920,213,art.PAPER)
    text(65,52,"339 HISTORICAL TRIPLES    /    ONE INJECTED CONTROL    /    GO + GIT",28,BLUE,"b")
    text(65,152,"Every pair passed. What about all three?",64,INK,"h")
    return im


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--voice",type=Path)
    mode.add_argument("--preview",action="store_true")
    mode.add_argument("--render",action="store_true")
    args=parser.parse_args()
    evidence()
    voice()
    if args.voice:
        art.synthesize(args.voice)
    else:
        film.render_movie(args.preview,CUES,frame,poster,TITLE)
