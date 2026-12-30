"""Narrated walkthrough of the two-goroutine, real Git fixture study."""

import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

import trajectory_film as film

art = film.art
HERE = Path(__file__).resolve().parent
CACHE = HERE / ".film"
STEM = HERE / "two-green-checks"
TITLE = "A clean Git merge can lose an edit | Two concurrent Go writers"
CUES = [
    ("route",0,"Both writers passed their tests. Git merged their code. | So why did a VIP request miss the priority queue?"),
    ("repo",0,"We built a small dispatch service in Go. | Two goroutines edit separate Git worktrees from one starting commit."),
    ("repo",1,"The first writer's claim expires. The second takes ownership. | The old commit can be reviewed, but it cannot publish itself."),
    ("repo",2,"The owner tries a real Git merge in an isolated checkout. | We compare five rules for deciding whether to accept it."),
    ("repo",3,"We tested ten deliberately chosen pairs of edits. | Each of the twenty branches passed on its own."),
    ("budget",0,"Here's one pair. The original code allows two attempts, | each lasting thirty milliseconds."),
    ("budget",1,"One writer adds a third attempt. The other raises the timeout. | Each change alone stays within a hundred milliseconds."),
    ("budget",2,"Git accepts both edits. Together, they allow a hundred and twenty | milliseconds. The existing test catches that regression."),
    ("route",1,"Now look at the priority customer. One writer handles empty names, | but returns every other name directly."),
    ("route",2,"The other writer adds a priority label for VIP requests. | Git keeps both functions. The existing tests pass."),
    ("route",3,"Follow the call. It returns VIP without consulting the label. | The code is still there, but its behavior has disappeared."),
    ("route",4,"We added a test for what each writer meant to change. | This one fails, so the proposed merge goes to review."),
    ("depth",0,"Even those checks missed a different interaction. | One writer introduced a shortcut for queues below twelve jobs."),
    ("depth",1,"The other reduced capacity to eight. | At eight jobs, the shortcut would admit one more."),
    ("depth",2,"We gave the owner one more rule. A full queue must reject a job. | That rule blocks the merge before publication."),
    ("depth",3,"After each decision, separate tests checked routing and queue depths | from zero through one hundred. They did not choose the commit."),
    ("results",0,"Sending everything to review meant ten reviews. | Accepting every clean Git merge left only one."),
    ("results",1,"But two of those merges broke the build or existing tests. | Two others passed those tests and failed the later audit."),
    ("results",2,"Checking both writers' intentions caught the routing mistake. | The full queue rule caught the other failure."),
    ("results",3,"In the end, five pairs merged automatically and five needed review. | No published result failed the checks we ran."),
    ("end",0,"These are ten constructed examples, not a production success rate. | One pair even made the same change twice."),
    ("end",1,"The lesson is to check what the program still does. | A clean merge alone cannot tell you which behavior survived."),
]

def voice_setup():
    CACHE.mkdir(exist_ok=True)
    art.CACHE=CACHE
    art.CUES=[(s,i,t.replace("VIP","V I P")) for s,i,t in CUES]


text,rect,line,dot,label=art.text,art.rect,art.line,art.dot,art.label
INK,GRAY,WHITE,PAPER,RULE=art.INK,art.GRAY,art.WHITE,art.PAPER,art.BORDER
GREEN,BLUE,RED,ORANGE=art.TEAL,art.BLUE,art.RED,art.AMBER
MINT,ICE,PINK,GOLD=art.MINT,art.ICE,art.PINK,art.GOLD
PLUM,VIOLET=film.PLUM,film.VIOLET
AQUA,MUTE,CORAL=art.AQUA,film.MUTE,film.CORAL
POLICIES={"review":"Review everything","git_only":"Git alone","suite":"+ Existing tests",
          "intents":"+ Writer checks","contract":"+ Queue rule"}


@lru_cache(None)
def evidence():
    path=HERE/"git-results"
    report=json.loads((path/"runs.json").read_bytes())
    cases={r["pair"]["name"]:r for r in report["cases"]}
    with (path/"summary.csv").open(encoding="utf8") as f:
        table=list(csv.DictReader(f))
    assert len(cases)==10 and len(table)==5
    for r in cases.values():
        assert all(all(b["checks"]["tests"].values()) and b["checks"]["builds"]
                   for b in r["branches"])
        assert len(r["decisions"])==5
    for j,row in enumerate(table):
        col=[r["decisions"][j] for r in cases.values()]
        assert all(d["policy"]==row["policy"] for d in col)
        assert int(row["merged"])==10-int(row["reviews"])
        for field,key in (("reviews","review"),("build_or_suite_failure","build_or_suite_failure"),
                          ("owner_behavior_lost","lost_owner_behavior"),("holdout_failed","holdout_failed")):
            assert int(row[field])==sum(d[key] for d in col)
    assert [int(r["reviews"]) for r in table]==[10,1,3,4,5]
    assert [int(r["holdout_failed"]) for r in table]==[0,2,2,1,0]
    assert [int(r["build_or_suite_failure"]) for r in table]==[0,2,0,0,0]
    assert not cases["bypassed_route"]["candidate"]["tests"]["TestIntentB"]
    assert not cases["fast_path"]["candidate"]["tests"]["TestFullQueue"]
    assert not cases["retry_budget"]["candidate"]["tests"]["TestRetryBudget"]
    return cases,table


def heading(title,chapter,badge=""):
    rect(0,0,1920,900,PAPER)
    text(65,53,"QUEUE-AWARE AGENTS    /    "+chapter,26,BLUE,"b")
    text(1850,53,"GO + GIT     /     SYNTHETIC FIXTURES     /     RAVI BAJAJ",24,GRAY,"b","rm")
    line(65,98,1855,98,width=2)
    text(65,164,title,55,INK,"h",width=1400 if badge else 1775)
    if badge:
        label(1500,163,badge,BLUE,ICE,350)


def banner(head,detail,bad=False):
    rect(65,679,1790,170,INK,12)
    text(106,728,head,28,CORAL if bad else AQUA,"b")
    text(106,797,detail,40,WHITE,"b",width=1700)


def code(x,y,w,h,head,lines,highlight=-1):
    rect(x,y,w,h,INK,12)
    text(x+34,y+50,head,27,MUTE,"b")
    line(x+34,y+92,x+w-34,y+92,color="#486379",width=2)
    pitch=(h-108)//len(lines)
    for j,s in enumerate(lines):
        if highlight==j:
            rect(x+14,y+100+pitch*j,w-28,pitch,"#284957",6)
        text(x+35,y+100+pitch//2+pitch*j,s,36,AQUA if j==highlight else WHITE,"c",width=w-66)


def repo_scene(step):
    case=evidence()[0]["separate_files"]
    heading(["One starting point, two real Git worktrees","A's lease expires. B holds the claim.",
             "Test one candidate before changing the shared ref.","All twenty branches passed alone."][step],
            "01   /   DESIGN","10 change pairs")
    rect(65,244,1789,390,WHITE,12,RULE)
    for i,b in enumerate(case["branches"]):
        y=337+195*i
        color=[BLUE,PLUM][i]
        line(250,436,420,y,1150,y,1350,436,color=color,width=7)
        dot(638,y,17,color)
        text(683,y-42,["A   /   policy.go","B   /   route.go"][i],33,color,"b")
        text(683,y+47,b["commit"][:9],30,GRAY,"c")
        if step:
            label(970,y-42,["STAGED","OWNER"][i],color,[ICE,VIOLET][i],178)
    for x,h,key in [(250,"BASE","base"),(1350,"CANDIDATE","merge")]:
        dot(x,436,25,INK)
        dot(x,436,10,WHITE)
        text(x,377,h,26,INK,"b","mm")
        text(x,501,case[key][:9],29,GRAY,"c","mm")
    if step>=2:
        line(1376,436,1596,436,color=GREEN,width=6)
        label(1578,436,"TEST",GREEN,MINT,193)
    banner(["PARALLEL EDITS","OWNERSHIP","MATCHED POLICY COMPARISON","BEFORE THE MERGE"][step],
           ["Each goroutine commits its own change on a private branch.",
            "An expired claim can submit a patch, not overwrite the shared file.",
            "Same Git tree, five choices: publish the merge or keep B's commit.",
            "The original tests and each writer's new assertion passed on that branch."][step])


def budget(step):
    heading(["How much time can retries consume?","Each branch fits the budget alone.",
             "The combination costs 120 ms."][step],"02   /   RETRY BUDGET","100 ms limit")
    rect(65,235,1790,406,WHITE,12,RULE)
    line(1600,258,1600,620,color=RED,width=3)
    for i,(name,n,ms) in enumerate([("Base",2,30),("Writer A",3,30),("Writer B",2,40),("Merged",3,40)]):
        if step==0 and i or step==1 and i==3:continue
        y=299+i*94
        text(100,y,name,33,INK,"b")
        text(333,y,f"{n} x {ms} ms",31,GRAY,"c")
        for j in range(n):
            rect(740+8.6*ms*j,y-27,8.6*ms-5,54,[GRAY,BLUE,PLUM,RED][i],5)
        text(681,y,f"{n*ms}",35,RED if i==3 else INK,"h","rm")
    if step==2:
        msg=evidence()[0]["retry_budget"]["candidate"]["notes"][0].split(": ",1)[1]
        banner("GIT MERGE    PASS     /     TestRetryBudget    FAIL",msg,True)
    else:
        banner("policy.go",["Attempts() * TimeoutMS() must not exceed 100 ms.",
                             "A changes Attempts(). B changes TimeoutMS()."][step])


def route(step):
    heading(["A clean merge can lose behavior.","A handles an empty customer name.",
             "B assigns VIP requests to priority.","The merged route bypasses Label().",
             "Check the behavior B added."][step],"03   /   ROUTING" if step else "GIT MERGE EXPERIMENT",
             "Git merged cleanly")
    code(65,235,873,378,"A    /    route.go",["func Route(customer string) string {",
        '  if customer == "" {','    return "default"',"  }","  return customer","}"],4 if step!=1 else 2)
    code(963,235,892,378,"B    /    route.go",["func Label(customer string) string {",
        '  if customer == "vip" {','    return "priority"',"  }","  return customer","}"],2)
    if step==4:
        banner("TestIntentB    FAIL     /     KEEP B AND REVIEW A",
               'Expected Route("vip") == "priority". Got "vip".',True)
    elif step==2:
        banner("EXISTING SUITE    PASS",'The original route test only asked whether "sales" reached "sales".')
    elif step==1:
        banner("A'S BRANCH    PASS",'An empty name now reaches "default". Nonempty names return unchanged.')
    else:
        banner("MERGED OUTPUT    /    LABEL NEVER CALLED",
               'Route("vip")    returns    "vip"                  Expected    "priority"',True)


def depth(step):
    heading(["A new shortcut avoids a capacity lookup.","Capacity is now eight. The shortcut still says twelve.",
             "A full queue must reject the next job.","Check the selected commit after the decision."][step],
            "04   /   ADMISSION CONTROL","Capacity = 8" if step else "Capacity = 16")
    code(65,238,913,380,"A    /    policy.go    /    CanStart",[
        "if depth < 0 { return false }","if depth < 12 {","    return true","}","return depth < Capacity()"],2 if step else 1)
    rect(1006,238,849,380,WHITE,12,RULE)
    text(1052,295,"QUEUE DEPTH    /    8 JOBS",29,GRAY,"b")
    for i in range(16 if not step else 8):
        rect(1054+93*(i%8),354+(i//8)*86,78,70,PLUM if i<8 else VIOLET,7)
        if i<8:
            text(1092+93*i,389,str(i+1),27,WHITE,"b","mm")
    if step:
        text(1052,506,"8 < 12",46,RED,"c")
        text(1798,506,"Admit another job",34,RED,"b","rm")
    text(1052,565,["Eight free slots","No free slots","Reject the merge","Held-out depth check failed"][step],29,GRAY,"b")
    banner(["BRANCH A    PASS","B REDUCES CAPACITY","TestFullQueue    FAIL","HELD-OUT AUDIT    /    WITHOUT THE QUEUE RULE"][step],[
        "Reject negative depths. Accept depths below twelve without checking capacity.",
        "Both writer checks pass. The merged code admits a ninth job.",
        "CanStart(Capacity()) must be false. Keep the current file and review.",
        "Writer checks alone accepted this merge. The later audit caught it."][step],step in (1,2,3))


def results(step):
    _,table=evidence()
    heading(["How many reviews did each rule leave?","A clean merge missed four failures.",
             "The two extra checks catch different mistakes.","Five automatic merges. Five reviews."][step],
            "05   /   RESULTS","10 pairs per policy")
    for x,title in zip([96,790,1020,1310,1680],["RULE","MERGED","REVIEW","BUILD / SUITE FAIL","HELD-OUT FAIL"]):
        text(x,269,title,25,GRAY,"b","lm" if x==96 else "mm")
    for i,row in enumerate(table):
        y=342+i*86
        focus=i in [(0,1),(1,2),(3,4),(4,)][step]
        rect(65,y-37,1788,76,MINT if i==4 and focus else ICE if focus else WHITE,8,RULE)
        text(94,y,POLICIES[row["policy"]],34,INK,"b")
        for j,k in enumerate(["merged","reviews","build_or_suite_failure","holdout_failed"]):
            v=int(row[k])
            text([790,1020,1310,1680][j],y,str(v),39,RED if j>=2 and v else GREEN if j>=2 else INK,"h","mm")
    text(69,782,"A build failure has no runtime result. Failed checks count selected files, not rejected candidates.",31,INK,"b")
    text(69,847,"Same ten pairs for every row. Later rules add requirements to the preceding automated rule.",27,GRAY)


def conclusion(step):
    heading("Which changes shipped automatically?","06   /   DECISION LOG","10 constructed pairs")
    cases,_=evidence()
    names=["Different files","Separate functions","Identical edit","Two helper files","Compatible routing",
           "Same line","Duplicate function","Retry budget","Bypassed routing","Full queue"]
    for i,(key,r) in enumerate(cases.items()):
        x=65+909*(i//5)
        y=255+(i%5)*78
        decision=r["decisions"][-1]
        color,shade=(ORANGE,GOLD) if decision["review"] else (GREEN,MINT)
        rect(x,y-29,878,66,shade,7)
        text(x+30,y,names[i],31,INK,"b")
        text(x+850,y,decision["reason"].replace("_"," ").upper(),26,color,"b","rm")
    banner("SCOPE" if not step else "QUEUE-AWARE MERGE",
           "Synthetic Go changes. No measured labor savings or production failure rates." if not step else
           "Only the owner promotes a tested commit. Everything else stays in review.")


@lru_cache(maxsize=2)
def still(idx):
    scene,step,caption=CUES[idx]
    img=art.canvas()
    {"repo":repo_scene,"route":route,"budget":budget,"depth":depth,"results":results,"end":conclusion}[scene](step)
    art.footer(caption)
    return img


def frame(idx,t,progress):
    img=art.canvas(still(idx).copy())
    s,i,_=CUES[idx]
    if s=="repo":
        u=art.smooth(t/.78)
        x=250+1100*u
        for y,c in [(337,BLUE),(532,PLUM)]:
            yy=436+(y-436)*max(0,min(1,(x-250)/170,(1350-x)/200))
            dot(x,yy,14,c)
            dot(x,yy,6,WHITE)
    elif s=="budget" and i:
        y=299+(3 if i==2 else 1+int(t>.5))*94
        dot(740+min(1,t*1.4)*8.6*(120 if i==2 else 90 if t<=.5 else 80),y,10,WHITE)
    elif s=="route" and i==3:
        dot(87,357+45*int(4.999*art.smooth(t/.62)),8,art.ORANGE)
    elif s=="depth" and i==3:
        dot(1054+716*art.smooth(t),603,9,BLUE)
    rect(0,1072,progress*1920,8,AQUA)
    return img


def poster():
    img=art.canvas()
    route(0)
    rect(0,0,1920,214,PAPER)
    text(65,53,"TWO GOROUTINES    /    REAL GIT MERGES    /    TEN TEST CASES",27,BLUE,"b")
    text(65,160,"Git merged it. Did both edits survive?",59,INK,"h")
    return img


def produce(preview):
    evidence()
    film.render_movie(preview,CUES,frame,poster,TITLE)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--voice",type=Path)
    mode.add_argument("--preview",action="store_true")
    mode.add_argument("--render",action="store_true")
    args=parser.parse_args()
    voice_setup()
    if args.voice:
        art.synthesize(args.voice)
    else:
        produce(args.preview)
