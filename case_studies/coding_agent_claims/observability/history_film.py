"""Narrate the public-history replay. Generate audio before preview/render."""
import argparse
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import git_film as design
from history_report import ROOT, score, summarize

art, film = design.art, design.film
text, rect, line, dot = design.text, design.rect, design.line, design.dot
banner = design.banner
BLUE, TEAL, RED, AMBER = art.BLUE, art.TEAL, art.RED, art.AMBER
WHITE, INK, GRAY, BORDER = art.WHITE, art.INK, art.GRAY, art.BORDER
MINT, ICE, GOLD, PINK = art.MINT, art.ICE, art.GOLD, art.PINK
TITLE = "What survives a late write? | 25 real Git merges in Go"
CUES = [
 ("example",0,"These two branches each passed two hundred and nineteen tests. | Could a late delivery still undo a fix?"),
 ("example",1,"One branch fixed the order of flags after renaming. | The other trimmed spaces around boolean values."),
 ("example",2,"We tried replacing the current code with the late branch. | The current branch's sorting test failed."),
 ("example",3,"Merging instead kept both changes. All two hundred and twenty | tests passed. The result matched the maintainers' tree exactly."),
 ("sample",0,"We screened sixty-nine historical merges in three open source | Go libraries. Both sides had to change implementation code."),
 ("sample",1,"Twenty-five qualified. Two goroutines tested the parents | independently. Git then gave us three conflicts and twenty-two clean merges."),
 ("matrix",0,"Each square is one merge. All twenty-two clean results | matched the recorded trees. But could we run their tests today?"),
 ("matrix",1,"Seventeen passed. One failed a test that also failed on a parent. | Four could not run here. We did not count those as passes."),
 ("matrix",2,"Requiring both parents to pass as well left fifteen candidates. | We checked those against each parent's original tests, separately."),
 ("audit",0,"Here are the same fifteen cases. The late branch alone passed | the current tests only three times. Ten failed, and two could not run."),
 ("audit",1,"After merging, all fifteen passed the current tests. | But only nine also passed the other branch's original tests."),
 ("audit",2,"Five failed those older tests. One could not run them. | A disagreement can mean a changed requirement, not a lost edit."),
 ("revert",0,"For example, one project deliberately reversed a change | to how short flags consume the next argument."),
 ("revert",1,"Two merges lacked the same three old test names. | Automatically restoring them could restore a superseded expectation."),
 ("race",0,"Now for a different question. What if the branch moves | while a tested result is waiting to publish?"),
 ("race",1,"We injected that delay using real successor commits. | An unconditional write moved the branch back in all twenty-one trials."),
 ("race",2,"Checking the expected revision blocked every stale write. | Sixteen of those newer commits changed Go files."),
 ("race",3,"This was a forced race in disposable repositories. | It does not measure how often developers see this problem."),
 ("results",0,"Back to the original twenty-five. Reviewing everything | sends twenty-five cases to people. Testing the merged package leaves eight."),
 ("results",1,"Requiring green parents as well leaves ten reviews. | Checking test names leaves twelve. Comparing functions added no more."),
 ("results",2,"Our strictest rule also requires both original suites. | Nine merges qualify, and sixteen go to review."),
 ("results",3,"Check the revision to prevent a stale write. Use tests to check | behavior. Ask a reviewer when the requirements disagree."),
]
def voice():
    film.CACHE.mkdir(exist_ok=True)
    art.CACHE = film.CACHE
    art.CUES = CUES


@lru_cache(None)
def evidence():
    selected, runs, audits, rows = score(ROOT)
    table = list(summarize(rows))
    events = json.loads((ROOT/"delivery.json").read_bytes())
    assert [s["Source"]["Project"] for s in selected]==["spf13/pflag","julienschmidt/httprouter","google/uuid"]
    assert [len(s["Scanned"]) for s in selected] == [15,21,33]
    assert list(Counter(r["repo"] for r in rows).values())==[12,3,10]
    assert [r["accepted"] for r in table]==[0,22,17,15,13,13,9]
    assert [table[1][k] for k in ("passed","failed","unavailable","same_tree")]==[17,1,4,22]
    p=runs[0]
    assert [len(p[k]["Tests"]) for k in ("Left","Right","Combined")]==[219,219,220]
    assert "TestVisitSortedFlagsAfterRenormalizing" in audits[0]["StaleOwner"]["Problems"]
    assert [r["MissingTests"] for r in runs if r["Decisions"]["test_union"]=="missing parent test"]==[runs[7]["MissingTests"]]*2
    assert len(runs[7]["MissingTests"])==3
    subset=[r for r in rows if r["suite"]]
    assert [Counter(r[k] for r in subset) for k in ("stale","owner","topic")]==[
        {"pass":3,"failed":10,"unavailable":2},{"pass":15},{"pass":9,"failed":5,"unavailable":1}]
    assert [e["Merge"] for e in events]==[r["Merge"] for r in runs]
    active=[e for e in events if e["Status"]=="injected"]
    assert len(active)==21 and sum(bool(e["Changed"]) for e in active)==16
    assert all(e["Checked"]==e["Next"]!=e["Blind"]==e["Merge"] for e in active)
    return selected,runs,audits,rows,table,active


def title(section, name, badge):
    text(65,53,"OPEN SOURCE     /     "+section,26,BLUE,"b")
    text(1850,53,"GO + GIT     /     HISTORICAL REPLAY     /     RAVI BAJAJ",24,GRAY,"b","rm")
    line(65,98,1855,98,width=2)
    text(65,164,name,55,INK,"h",width=1400)
    art.label(1500,163,badge,BLUE,ICE,350)


def example(k):
    run = evidence()[1][0]
    title("01    FLAG PARSING",["Two green branches. One lost fix?", "Separate fixes on a shared base",
          "The late branch fails the sorting test","The merge preserves both fixes"][k], "spf13/pflag   #592")
    for i,(name,file,change,detail,fg,bg) in enumerate([
        ("CURRENT", "flag.go", "Re-sort renamed flags", "Clear the cached flag order",BLUE,ICE),
        ("LATE", "bool_slice.go", "Trim spaces in a list", "Parse each trimmed value",design.PLUM,design.VIOLET)]):
        x=65+912*i
        rect(x,244,878,365,WHITE,14,BORDER)
        art.label(x+47,315,name,fg,bg,190)
        text(x+820,315,run[["Owner","Topic"][i]][:9],31,GRAY,"c","rm")
        text(x+48,420,change if k else file,47,INK,"h")
        text(x+48,523,detail if k else file.split(".")[0]+"   /   "+str(len(run[["Left","Right"][i]]["Tests"]))+" tests passed",34,fg,"b")
    if k==2: banner("REPLACE    /    CURRENT TEST FAILS","TestVisitSortedFlagsAfterRenormalizing",True)
    elif k==3: banner("MERGE    /    "+run["Merge"][:9],"220 tests passed. Exact match with the recorded tree.")
    elif k: banner("SHARED BASE    /    "+run["Base"][:9],"Which version should the current owner publish?")
    else: banner("TWO GOROUTINES    /    SEPARATE SNAPSHOTS","219 tests passed on each branch. Will both changes survive?")


def sample(k):
    title("02    SELECTION","Which merges qualify?" if not k else "25 real merges, replayed from both parents","3 Go libraries")
    for i,s in enumerate(evidence()[0]):
        y=300+125*i
        rect(65,y-45,1790,100,WHITE,10,BORDER)
        text(103,y,s["Source"]["Project"],37,INK,"b")
        n=sum("Skip" not in p for p in s["Scanned"])
        text(848,y,f'{len(s["Scanned"])} screened',34,GRAY,"b")
        for j in range(12):
            rect(1147+39*j,y-15,30,32,BLUE if j<n else ICE,4)
        text(1800,y,f"{n} used",36,BLUE,"b","rm")
    banner("REPLAY    /    git merge-tree" if k else "SELECTION    /    LATEST 12 ELIGIBLE PAIRS PER LIBRARY, IF AVAILABLE",
           "22 clean merges. Three conflicts require review." if k else
           "Both parents changed non-test Go files in the root package.")


COLORS={"pass":TEAL,"unavailable":AMBER,"failed":RED,"conflict":GRAY,"exact":BLUE,"review":GRAY}
def strip(y,values):
    for i,status in enumerate(values):
        w=1110/len(values)
        x=665+i*w
        rect(x,y-32,w-5,67,COLORS[status],6)
        text(x+(w-5)/2,y,{"pass":"P","failed":"F","unavailable":"?","conflict":"C","review":"R","exact":"="}[status],26,WHITE,"b","mm")


def matrix(k):
    title("03    OUTCOMES",["22 exact matches. Three conflicts.","Only 17 merged packages passed here.","15 passed on all three versions."][k],"25 pairs")
    rows=evidence()[3]
    for i,(name,value) in enumerate([("Recorded Git tree",["exact" if r["tree_match"] else "conflict" for r in rows]),
                                 ("Merged package",[r["candidate"] for r in rows]),
                                 ("Parents and merge",["pass" if r["suite"] else "review" for r in rows])][:k+1]):
        y=288+i*118
        text(72,y,name,38,INK,"b")
        strip(y,value)
    text(72,619,"= exact     C conflict     P pass     F failed     ? unavailable     R review",30,GRAY,"b")
    banner(["INDEPENDENT CHECK","CURRENT TOOLCHAIN","MATCHED SUBSET"][k],
           ["Git tree equality includes the entire repository, not just Go files.",
            "One existing failure. Four builds or vet checks blocked testing.",
            "12 pflag and 3 uuid merges. No httprouter merge passed this filter."][k])


def audit(k):
    title("04    CROSS-TESTS",["Would a late replacement pass?","Check both sets of original tests.","Disagreement needs interpretation."][k],"Same 15 pairs")
    data=[r for r in evidence()[3] if r["suite"]]
    for i,(name,key) in enumerate([("Late code / current tests","stale"),("Merged / current tests","owner"),("Merged / topic tests","topic")][:1 if not k else 3]):
        y=288+i*118
        text(72,y,name,37,INK,"b")
        v=[r[key] for r in data]
        strip(y,v)
        text(1833,y,str(v.count("pass")),34,TEAL,"h","rm")
    text(72,619,"P passed     F failed     ? could not run                                     Each column is the same merge across rows.",29,GRAY,"b")
    banner(["COUNTERFACTUAL REPLACEMENT","SAME CODE, DIFFERENT TEST SUITES","ORIGINAL TOPIC TESTS"][k],
           ["3 passed, 10 failed, 2 unavailable. The late branch is not the merge.",
            "All 15 passed the current tests. Nine passed both original suites.",
            "5 failed, 1 unavailable. A prior test can specify outdated behavior."][k])


def revert(k):
    title("05    A REVERT","What should a short flag consume?" if not k else "Three missing names, twice.","spf13/pflag")
    for j,(sha,what,detail) in enumerate([("d77ebfa","Change #511","Alter short flag parsing"),
                                         ("226db18","Revert #564","Restore prior parsing"),
                                         ("a49b7b44","Merge #560","Older tests disagree")]):
        x=65+j*611
        rect(x,264,566,302,WHITE,12,BORDER)
        text(x+45,334,sha,34,GRAY,"c")
        text(x+45,410,what,44,AMBER if j==1 else INK,"b")
        text(x+45,506,detail,31,GRAY,"b")
        if j<2:line(x+566,415,x+611,415,color=BLUE,width=5)
    banner("TEST HISTORY" if not k else "SAME MISSING TESTS    /    a49b7b44  +  798f6266",
            "The project explicitly reverted an earlier change to short flags." if not k else
            "A missing test name is a reason to check intent, not proof of loss.")


def race(k):
    e=evidence()[5][0]
    title("06    INJECTED DELAY",["A newer commit arrives before publication.","A blind write moves the branch back.",
          "A revision check refuses the late write.","Real commits. Imposed timing."][k],"21 late writes")
    for i,(name,c) in enumerate([("Blind write",RED),("Check revision",TEAL)]):
        y=329+185*i
        text(74,y,name,39,INK,"b")
        line(605,y,1560,y,color=BORDER,width=8)
        for x,sha in ((605,e["Merge"]),(1560,e["Next"])):
            dot(x,y,17,BLUE)
            text(x,y+55,sha[:9],30,INK,"c","mm")
        show=k>i
        text(1080,y-47,("Rolled back" if i==0 else "Newer commit kept") if show else "Newer commit arrives",32,c if show else GRAY,"b","mm")
        if show: text(1830,y,"21 / 21",38,c,"h","rm")
    banner("STRESS TEST    /    DISPOSABLE GIT REFS",[
          "22 clean merges. One had no later commit at the pinned tip.",
          "Updating a ref unconditionally can hide newer work from the branch.",
          "Reject the stale result. Rebuild on the new head before retrying.",
          "16 successors changed Go files. We did not measure real delay rates."][k])


def results(k):
    title("07    REVIEW WORKLOAD",["How many pairs still need review?","More checks, more reviews.",
          "Nine automatic merges. Sixteen reviews.","One check for timing. Another for behavior."][k],"25 pairs")
    table=evidence()[4]
    for j,i in enumerate([0,2,3,4,6]):
        if k==0 and j>1 or k==1 and j>3:continue
        y=282+j*79
        row=table[i]
        text(73,y,["Review everything","Merged tests","Also green parents","Also test names + functions","Also cross-test both suites"][j],34,INK,"b")
        for q,pair in enumerate(evidence()[3]):
            rect(700+38*q,y-22,32,44,TEAL if pair[row["rule"]] else "#f3c67b",4)
        text(1840,y,str(row["reviews"])+" reviews",29,AMBER,"b","rm")
    banner("GREEN    AUTOMATIC MERGE         /         AMBER    REVIEW",
         ["This is a count of decisions, not hours saved.",
          "The function check did not change any test-name decision.",
          "Exploratory: both original suites must pass on the merged code.",
          "Protect the revision. Escalate disagreements over intended behavior."][k])


@lru_cache(maxsize=2)
def still(index):
    scene,k,words=CUES[index]
    im=art.canvas()
    {"example":example,"sample":sample,"matrix":matrix,"audit":audit,"revert":revert,"race":race,"results":results}[scene](k)
    art.footer(words)
    return im


def frame(index,t,progress):
    im=art.canvas(still(index).copy())
    scene,k,_=CUES[index]
    u=art.smooth(min(1,t*1.35))
    if scene=="race":
        for i in range(2):
            x=1560-955*u if k>i and i==0 else 1560 if k>i else 605+955*u
            dot(x,329+185*i,22,(RED if i==0 else TEAL) if k>i else BLUE)
            dot(x,329+185*i,8,WHITE)
    elif scene in ("matrix","audit"):
        x=668+int(1100*u)
        line(x,235,x,570,color=INK,width=3)
    rect(0,1072,progress*1920,8,art.AQUA)
    return im


def poster():
    im=art.canvas()
    example(0)
    rect(0,0,1920,217,art.PAPER)
    text(65,58,"25 HISTORICAL MERGES    /    THREE OPEN-SOURCE GO LIBRARIES",28,BLUE,"b")
    text(65,154,"Can a late write undo a tested fix?",67,INK,"h")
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
