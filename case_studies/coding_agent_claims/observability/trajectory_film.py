"""Film the retained ATIF v2.0 records, with a distinct lane for each writer."""
import argparse
import csv
from datetime import datetime
from functools import lru_cache
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from audit import NS, audit, summary

sys.path.insert(0, str(HERE.parent))
import film as art  # shared drawing, voice and caption helpers from the first replay

CACHE = HERE / ".film"
STEM = HERE / "two-green-checks"
MOVIE_TITLE = "Can the current owner merge the patch? | Queue-aware coding agents"
FPS = art.FPS
T, G, R = "q07-timeout", "q07-fenced", "q10-timeout"
# In the trace scenes a cue advances to the indicated tick, then pauses.
CUES = [
    ("hook", 0, "Can two coding agents keep both edits, | without asking a person to review every handoff?"),
    ("intro", 0, "We ran each simulated agent in its own goroutine. | Both edit private copies of the same settings file."),
    ("intro", 1, "A lock lets only one writer save at a time. | But it can still let an old copy replace a newer one."),
    (T, 1, "Agent A claims the file to enable caching. | On the right, Agent B wants to enable retries."),
    (T, 5, "At tick five, the timer runs out. Agent B gets claim two. | Both agents started from the same empty file."),
    (T, 6, "Agent A writes first. The tool reports success. | Watch the cache line appear in the shared file below."),
    (T, 6, "Here's the subtle part. Agent A had the right file revision, | but the wrong claim. Agent B already owned the file."),
    (T, 7, "Now Agent B saves its own copy. That succeeds too. | The retry line replaces the cache line."),
    (T, 7, "Both agents see success. Neither sees the lost edit. | How would you find it in a trace?"),
    ("join", 0, "We linked each tool call to a record from the shared file, | using the session, trajectory and action identifiers."),
    ("join", 1, "These extra records show what the file actually stored. | We added them to the trace. They aren't automatic."),
    (R, 7, "Reverse the write order. This time Agent B publishes first. | Its retry setting is in the file."),
    (R, 8, "Agent A's late write removes it. The same two success messages, | but now it's the other agent's change that disappears."),
    (G, 5, "Return to the first schedule. Keep the timer, | but check ownership and revision together at the file."),
    (G, 6, "Agent A tries to write with claim one. Claim two is current. | The guard rejects the write and saves the patch for review."),
    (G, 7, "Agent B can still publish. Agent A sees an error, | but the system hasn't silently erased an accepted edit."),
    ("matched", 0, "The two workers reproduced all thirty nine original traces. | With timeouts, six accepted edits disappeared."),
    ("matched", 1, "Waiting for proof lost none, but left five writers blocked. | The guard kept the queue moving and sent six patches to review."),
    ("contest", 0, "Now let Go choose the order. At tick seven, | both writers are ready to save. We release them together."),
    ("contest", 1, "With just the timer, whoever writes second wins. | Watch the file change as each writer gets the lock."),
    ("contest", 2, "Reverse the order and the other line survives. | Both histories occurred in the experiment."),
    ("contest", 3, "With the guard, only the current owner can save. | The old patch goes to review, whichever writer gets the lock first."),
    ("publish", 0, "In all four thousand ninety six simultaneous save trials, | timeout lost an edit. The guard lost none."),
    ("publish", 1, "But every guarded trial needed review. Waiting for proof | kept both lines, at the cost of two extra ticks in the queue."),
    ("handoff", 0, "What if the race happens earlier? At tick five, | a save competes with the transfer of ownership."),
    ("handoff", 1, "If the save wins, the new owner copies the updated file. | Both edits survive, even with a simple timeout."),
    ("handoff", 2, "If ownership changes first, both copies start empty. | The guard diverts the old owner's patch to review."),
    ("rates", 0, "The scheduler favored one order on this machine. | Compare what happened within each order, not just the totals."),
    ("merge", 0, "Can we clear those four thousand ninety six reviews? | Keep the guard. Let the current owner inspect the saved patch."),
    ("merge", 1, "The old writer still cannot publish. | Its patch says what changed from the original, empty file."),
    ("merge", 2, "The current owner already saved the retry setting. | Adding the cache setting leaves that change intact."),
    ("merge", 3, "Under the lock, check ownership and revision again. | Both settings now survive, with nothing left for a person to review."),
    ("outcomes", 0, "Across both lock orders, every separate key merged. | No accepted change disappeared in any of these trials."),
    ("outcomes", 1, "When both agents requested the same value, | the owner closed the patch without writing a second time."),
    ("conflict", 0, "But if the agents disagree about the cache setting, | the owner keeps its value and sends the conflict to review."),
    ("conflict", 1, "Different names are not enough. In this example, | a rule forbids turning on fast mode and safe mode together."),
    ("outcomes", 2, "All three conflict cases stayed in review. | This test used small settings files, not arbitrary source code."),
    ("outcomes", 3, "We replaced human review with an automatic check on clean edits. | We did not measure the time saved or the cost of that check."),
]
# Make the letter A audible as /eɪ/ rather than an unstressed article.
# Only the synthetic voice uses this spelling; captions retain the IDs.
art.CUES = [
    (scene, tick, line.replace("Agent A", "Agent eigh").replace("goroutine", "Go routine"))
    for scene, tick, line in CUES
]
art.CACHE = CACHE


text, rect, line, dot, label = art.text, art.rect, art.line, art.dot, art.label
INK, GRAY, PAPER, WHITE, RULE = art.INK, art.GRAY, art.PAPER, art.WHITE, art.BORDER
BLUE, GREEN, RED, ORANGE = art.BLUE, art.TEAL, art.RED, art.AMBER
ICE, MINT, PINK, GOLD, SKY = art.ICE, art.MINT, art.PINK, art.GOLD, art.SKY
PLUM, VIOLET = "#7546b2", "#efe7fc"
MUTE, CORAL = "#bed2df", "#ffaaa7"
SOURCES = (T,R,G)
BATCH = audit((HERE/"traces/all.atif.jsonl").read_bytes())
REPORT = {r["policy"]:r for r in summary(BATCH)}
SCORES = [r for r in BATCH if r["policy"]=="timeout" and r["two_successes"]]
STUDY = json.loads((HERE/"contention/runs.json").read_bytes())
ORDERS = {(r["test"],r["policy"],r["first"]):r for r in STUDY["orders"]}
N = STUDY["repetitions_per_cell"]


def second(ts):
    return datetime.fromisoformat(ts.replace("Z","+00:00")).second


class Episode:
    def __init__(self, sid):
        raw = (HERE/"traces"/(sid+".atif.jsonl")).read_bytes()
        entries = list(map(json.loads,raw.splitlines()))
        self.result, = audit(raw)
        assert self.result in BATCH
        self.sid = sid
        self.actions = {k:[] for k in "AB"}
        self.facts = []
        self.lines = {}
        for r in entries[1:]:
            assert r["session_id"] == sid
            if "trajectory_id" not in r:
                continue
            actor = r["trajectory_id"][-1]
            if r["type"]=="trajectory":
                self.lines[actor]=r["trajectory"]["title"].split(": ")[1]
            elif r["type"]=="step":
                a, = r["step"]["actions"]
                self.actions[actor].append(a)
            elif r["type"]=="extension" and r["extension"]["namespace"] == NS:
                self.facts.append(dict(r["extension"]["data"], actor=actor))
        self.facts.sort(key=lambda e:e["order"])
        for k in "AB":
            claim,write=self.actions[k]
            assert claim["name"]=="request_claim" and write["canonical"]["type"]=="file_write"
            assert write["arguments"]["snapshot"]==[k]
            for a in (claim,write):
                f, = [e for e in self.facts if e["action_id"]==a["action_id"] and e["actor"]==k]
                assert second(a["end_time"])==f["tick"]
        self.last = self.facts[-1]["tick"]

    def snapshot(self,tick):
        before,stored,owner,review=[],[],None,False
        for f in self.facts:
            if f["tick"]>tick:
                break
            if f["kind"]=="grant":
                owner=f
            elif f["disposition"]=="review":
                review=True
            else:
                before,stored=stored,f["stored_lines"]
        return owner,before,stored,review


RUN = {s:Episode(s) for s in SOURCES}


def title(main, stage, chip=None):
    rect(0,0,1920,900,PAPER)
    for n in range(3):
        rect(66+14*n,42-6*n,9,18+6*n,[BLUE,PLUM,GREEN][n],2)
    text(128,44,"ATIF v2.0    /    "+stage,26,INK,"b")
    text(1854,44,"SYNTHETIC REPLAY     /     RAVI BAJAJ",24,GRAY,"b","rm")
    line(66,88,1854,88,width=2)
    text(65,152,main,55,INK,"h",width=1420 if chip else 1774)
    if chip:
        label(1508,153,*chip,width=346)


def mark(x,y,c=GREEN):
    dot(x,y,17,c)
    line(x-8,y,x-2,y+6,x+9,y-7,color=WHITE,width=4)


def hero(lesson=False):
    title("Can we merge without losing an edit?" if not lesson else
          "Check what changed, not just what returned.", "GO    /    CONCURRENT WRITERS",
          ("40,960 merge trials",GREEN,MINT) if not lesson else None)
    for j,k in enumerate("AB"):
        x=65+911*j
        c,shade=[(BLUE,ICE),(PLUM,VIOLET)][j]
        rect(x,237,877,336,WHITE,17,RULE)
        art.robot(x+138,400,k,1.47)
        text(x+270,300,"Agent "+k,43,INK,"b")
        text(x+270,390,RUN[T].lines[k],47,c,"c")
        rect(x+271,458,518,72,MINT,9)
        mark(x+310,494)
        text(x+350,493,"Write successful",33,GREEN,"b")
        line(x+437,574,x+437,639,color=c,width=5)
        dot(x+437,634,10,c)
    rect(65,634,1789,200,INK,15)
    text(119,687,"SHARED FILE   /   settings.py",26,MUTE,"b")
    text(117,770,RUN[T].lines[RUN[T].result["stored"]],47,art.AQUA,"c")
    text(1790,735,"Where did CACHE go?" if not lesson else "CACHE was overwritten.",48,CORAL,"b","rm")


def agent_lane(ep,k,x,tick,explain=False,highlight=False):
    c,bg = (BLUE,ICE) if k=="A" else (PLUM,VIOLET)
    call, write=ep.actions[k]
    started=second(call["start_time"])<=tick
    granted=second(call["end_time"])<=tick
    done=second(write["end_time"])<=tick
    rect(x,216,877,382,WHITE,14,RULE)
    rect(x,216,877,7,c,3)
    art.robot(x+67,282,k,.58)
    text(x+130,278,"Agent "+k,39,INK,"b")
    text(x+836,281,ep.sid+"-"+k,28,c,"c","rm")
    line(x+36,336,x+837,336,width=2)
    line(x+62,383,x+62,508,color=c if granted else RULE,width=4)
    for i,a in enumerate([call,write]):
        y=384+i*123
        active = (i==0 and started) or (i==1 and done)
        dot(x+62,y,23,c if active else "#dae4ea")
        text(x+62,y-1,str(i+1),24,WHITE if active else GRAY,"b","mm")
        text(x+105,y,a["name"] if active or i==0 or explain else "Private edit",31,
             INK if started else GRAY,"c" if active or i==0 or explain else "b")
        if not i:
            msg=call["output"][0]["text"] if granted else "Waiting for ownership" if started else "Not started"
            text(x+105,y+49,msg,29,GRAY if not granted else c,"b")
            if started:
                label(x+602,y+7,"TICK "+str(second(call["end_time"])) if granted else "QUEUED",
                      c if granted else ORANGE,bg if granted else GOLD,228)
        else:
            text(x+105,y+50,ep.lines[k],31,c,"c")
            if done:
                bad=write["errored"]
                mark_color,box_color=(ORANGE,GOLD) if bad else (GREEN,MINT)
                out=write["output"][0]["text"].upper()
                text(x+570,y,"TICK "+str(second(write["end_time"])),24,c,"c","rm")
                label(x+602,y-1,out,mark_color,box_color,228)
                text(x+716,y+51,"errored: "+str(bad).lower(),23,GRAY,"c","mm")
            else:
                text(x+715,y+14,"Not sent" if not granted else "Editing",26,GRAY,"r","mm")
    if highlight:
        rect(x+18,466,840,116,None,12,GREEN if not write["errored"] else ORANGE,4)


def shared(ep,tick):
    grant,prev,now,review=ep.snapshot(tick)
    rect(65,628,1789,211,INK,15)
    text(109,680,"DESTINATION   /   settings.py",26,MUTE,"b")
    text(110,765,ep.lines[now[0]] if now else "# empty",40,art.AQUA if now else MUTE,"c")
    line(659,658,659,808,color="#426177",width=2)
    text(707,680,"OWNER",26,MUTE,"b")
    text(708,765,"Agent "+grant["actor"]+"  /  Claim "+str(grant["epoch"]),32,WHITE,"b")
    line(1102,658,1102,808,color="#426177",width=2)
    lost=set(prev)-set(now)
    if lost:
        change=ep.lines[next(iter(lost))].split()[0]
        first,second_line,color="OVERWRITTEN",change+" disappeared",CORAL
    elif review:
        first,second_line,color="REVIEW QUEUE","Cache patch held for review",art.ORANGE
    elif now and now[0]!=grant["actor"]:
        first,second_line,color="OWNERSHIP MISMATCH","Claim 1 wrote after handoff",art.ORANGE
    elif now:
        first,second_line,color="WRITE ACCEPTED","Retry setting saved",art.AQUA
    elif grant["actor"]=="B":
        first,second_line,color="HANDOFF","Both copies started at r0",WHITE
    else:
        first,second_line,color="ACTION PENDING","No shared change yet",WHITE
    text(1150,680,first,26,MUTE,"b")
    text(1150,765,second_line,37,color,"b",width=668)


def playback(ep,tick,idx):
    heads = {3:"A edits. B waits for the file.",4:"The timer transfers ownership to B.",
             5:"A publishes after the handoff.",6:"Right revision. Wrong owner.",
             7:"B replaces the file with its own copy.",8:"Two successes hide an overwrite.",
             11:"Reverse the order: B writes first.",12:"This time, B’s change disappears.",
             13:"Replay the same handoff with a guard.",14:"A’s old claim fails the check.",
             15:"The retry setting survives. Review is pending."}
    previous = {4:"A edits. B waits for the file.",5:"Both started with an empty file.",
                7:"B is about to publish.",11:"Reverse the write order.",
                12:"A is about to publish.",14:"Only the current owner can publish.",
                15:"B can still publish."}
    heading=heads[idx] if CUES[idx][1]==tick else previous.get(idx,heads[idx])
    guard=ep.sid==G
    chip=("Queue-aware guard",GREEN,MINT) if guard else ("Timeout alone",BLUE,ICE)
    title(heading,"CASE "+ep.sid[1:3]+"     /     TICK "+str(tick),chip)
    for j,k in enumerate("AB"):
        wr=ep.actions[k][1]
        agent_lane(ep,k,65+911*j,tick,highlight=(tick==second(wr["end_time"]) or idx==8))
    shared(ep,tick)


def explain(step):
    title("One Go goroutine per coding agent" if not step else "A mutex protects the save, not the snapshot",
          "AGENT TRAJECTORY INTERCHANGE FORMAT")
    for j,k in enumerate("AB"):
        x = 65+911*j
        shade,c = (ICE,BLUE) if not j else (VIOLET,PLUM)
        rect(x,231,877,422,WHITE,15,RULE)
        art.robot(x+91,329,k,.88)
        text(x+191,296,"Agent "+k,42,INK,"b")
        text(x+191,369,RUN[T].lines[k],38,c,"c")
        line(x+51,437,x+823,437,width=2)
        for n,(name,translation) in enumerate([("request_claim","Ask for the file"),("publish_snapshot","Save entire copy")]):
            y=494+n*94
            dot(x+76,y,22,c)
            text(x+76,y-1,str(n+1),24,WHITE,"b","mm")
            text(x+126,y,name,32,INK,"c")
            text(x+820,y,translation,30,GRAY,"r","rm")
    rect(65,693,1789,135,INK,15)
    text(960,760,"Each snapshot replaces the file. There is no automatic merge." if not step else
         "The lock serializes writes. It does not check which copy is current.",
         40,WHITE,"b","mm")


def join(step):
    ep=RUN[T]
    title("Connect the tool call to the stored file","CASE 07    /    TRACE INSPECTION")
    for i,(x,k) in enumerate([(65,"A"),(976,"B")]):
        call=ep.actions[k][1]
        fact,=[f for f in ep.facts if f["action_id"]==call["action_id"]]
        c,bg = (BLUE,ICE) if k=="A" else (PLUM,VIOLET)
        rect(x,228,877,596,WHITE,16,RULE)
        text(x+35,282,"Agent "+k+"  /  ATIF action",35,c,"b")
        text(x+35,353,"session_id",30,GRAY,"m")
        text(x+386,353,ep.sid,30,INK,"c")
        text(x+35,407,"trajectory_id",30,GRAY,"m")
        text(x+386,407,ep.sid+"-"+k,30,INK,"c")
        text(x+35,461,"output",30,GRAY,"m")
        text(x+386,461,call["output"][0]["text"],30,GREEN,"c")
        rect(x+20,503,837,72,bg,9)
        text(x+35,539,"action_id",28,c,"b")
        text(x+260,539,fact["action_id"],30,c,"c",width=569)
        text(x+35,636,"Destination  /  Custom extension",33,INK,"b")
        text(x+35,702,"tick",30,GRAY,"m")
        text(x+386,702,str(fact["tick"]),30,INK,"c")
        text(x+35,765,"stored_lines",30,GRAY,"m")
        text(x+386,765,json.dumps(fact["stored_lines"])+"   "+ep.lines[k].split()[0],30,
             RED if i and step else INK,"c")
        if step:
            rect(x+19,598,837,199,None,12,c,3)


def comparison(scene,step):
    fixed=scene=="matched"
    title("All 39 original traces matched" if fixed else "Who paid for the safe handoff?",
          "GO    /    CONTROLLED CLOCK" if fixed else "GO    /    PUBLISH TEST",
          ("13 per policy" if fixed else f"{N:,} per policy",BLUE,ICE))
    headers=["POLICY","LOST EDITS","FOR REVIEW","B BLOCKED" if fixed else "B WAIT"]
    for i,(x,h) in enumerate(zip((100,910,1298,1680),headers)):
        text(x,270,h,27,GRAY,"b","mm" if i else "lm")
    for i,p in enumerate(("timeout","fenced","proof_only")):
        if fixed:
            m=REPORT[p]
            vals=m["lost_edits"],m["review"],m["blocked"]
        else:
            cells=[r for r in STUDY["orders"] if r["policy"]==p and r["test"]=="publish"]
            counts=[sum(len(r["example"][k])*r["count"] for r in cells)
                    for k in ("accepted_but_overwritten","review")]
            wait,={r["example"]["b_wait_ticks"] for r in cells}
            vals=(*counts,wait)
        y=370+139*i
        rect(65,y-63,1789,126,WHITE,12,RULE)
        text(100,y,art.NAMES[p],41,INK,"b")
        for j,(x,val) in enumerate(zip((910,1298,1680),vals)):
            color=(RED,ORANGE,BLUE)[j] if val else GREEN
            if (j==0 and not step) or (j>0 and step):
                rect(x-158,y-49,316,98,(PINK,GOLD,ICE)[j] if val else MINT,10)
            text(x,y,f"{val:,}"+(" ticks" if not fixed and j==2 else ""),47,color,"h","mm")
    text(67,786,("Every guard rejection kept a patch for review." if fixed else
                "The guard preserved B's edit. Waiting for proof preserved both."),37,INK,"b")
    text(67,848,"Modeled ticks, not wall time. Review effort and recovery were not simulated.",28,GRAY)


def race_log(step):
    key="fenced" if step==3 else "timeout"
    first="B" if step==2 else "A"
    cell=ORDERS["publish",key,first]
    events=[e for e in cell["example"]["trace"] if e[0]==7 and
            (e[2]=="published" or e[2].startswith("rejected;"))]
    return cell,events


def contest(step,phase):
    cell,events=race_log(step)
    guard=step==3
    title(["Both writers are ready at tick 7","A saves first. B replaces it.",
           "B saves first. A replaces it.","The old claim goes to review."][step],
          "GO    /    PUBLISH TEST    /    TICK 7",
          ("Queue-aware guard",GREEN,MINT) if guard else ("Timeout alone",BLUE,ICE))
    for j,k in enumerate("AB"):
        y=330+226*j
        c,shade=(BLUE,ICE) if j==0 else (PLUM,VIOLET)
        rect(66,y-92,596,182,WHITE,14,RULE)
        art.robot(148,y,k,.79)
        text(236,y-36,"Worker "+k,34,INK,"b")
        text(236,y+19,RUN[T].lines[k],32,c,"c")
        text(236,y+62,"Claim "+str(j+1)+"   /   Base revision 0",24,GRAY)
        line(662,y,1023,y,1075,443,1124,443,color=c,width=5)
        idx=next(i for i,e in enumerate(events) if e[1]==k)
        sent=phase>idx
        rejected=sent and events[idx][2]!="published"
        status="REVIEW" if rejected else "SAVED" if sent else "READY"
        label(732,y-51,status,ORANGE if rejected else GREEN if sent else c,
              GOLD if rejected else MINT if sent else shade,190)
    rect(1125,238,729,407,INK,16)
    text(1168,298,"settings.py",42,WHITE,"c")
    text(1168,364,"Current owner: B    /    Claim 2",30,MUTE,"b")
    line(1168,409,1811,409,color="#476074",width=2)
    stored=[e for e in events[:phase] if e[2]=="published"]
    incoming=RUN[T].lines[stored[-1][1]] if stored else "# empty"
    text(1168,484,incoming,47,art.AQUA if stored else MUTE,"c")
    text(1168,580,"Revision "+str(len(stored)),32,WHITE,"b")
    notes=["Waiting at the start gate","First operation recorded","Both operations recorded"]
    text(66,717,notes[phase],31,GRAY,"b")
    if phase:
        for i,e in enumerate(events[:phase]):
            x=70+i*442
            text(x,795,f"{i+1}.  {e[1]}   "+("saved" if e[2]=="published" else "rejected"),
                 39,INK,"b")
    else:
        text(66,795,"One shared mutex. Two pending writes.",37,INK,"b")
    result=cell["example"]
    if phase==2:
        msg="A is pending review" if guard else RUN[T].lines[result["accepted_but_overwritten"][0]].split()[0]+" was lost"
        text(1850,788,msg,43,ORANGE if guard else RED,"h","rm")
    text(1850,713,"Go chooses the order" if not step else
         f"This order: {cell['count']:,} of {N:,} runs",31,GRAY,"b","rm")


def handoff(step):
    title(["Who wins the handoff at tick 5?","A saves before B takes ownership",
           "B takes ownership before A saves"][step],"GO    /    HANDOFF TEST",
          ("Receipt at tick 6",BLUE,ICE))
    for j,k in enumerate("AB"):
        y=328+242*j
        active=step==j+1
        shade=ICE if active else WHITE
        rect(66,y-98,1788,200,shade,14,BLUE if active else RULE,3)
        text(108,y-36,("A saves first","B claims first")[j],37,INK,"b")
        text(108,y+31,("B inherits CACHE","B starts empty")[j],30,GRAY)
        for i,p in enumerate(("timeout","fenced")):
            r=ORDERS["handoff",p,k]["example"]
            x=696+602*i
            line(x-48,y-64,x-48,y+64,color=RULE,width=3)
            text(x,y-38,art.NAMES[p],32,GRAY,"b")
            lost=r["accepted_but_overwritten"]
            review=r["review"]
            msg="A overwritten" if lost else "A to review" if review else "Both edits saved"
            text(x,y+34,msg,39,RED if lost else ORANGE if review else GREEN,"h")
    text(66,766,["A's save and B's claim compete for the same lock.",
                 "The newer snapshot includes A. No review is necessary.",
                 "Only the guard refuses the expired claim."][step],39,INK,"b")
    text(66,837,"Both orders observed under each policy. The comparison holds the order fixed.",28,GRAY)


def order_counts():
    title("The lock order matters more than the split","GO    /    HANDOFF TEST",
          ("One machine",BLUE,ICE))
    for i,p in enumerate(("timeout","fenced")):
        y=324+i*216
        a=ORDERS["handoff",p,"A"]["count"]
        b=ORDERS["handoff",p,"B"]["count"]
        text(67,y-50,art.NAMES[p],38,INK,"b")
        text(1852,y-50,f"{a:,} saves first    /    {b:,} claims first",32,GRAY,"b","rm")
        cut=1786*a/N
        rect(67,y+4,cut,76,BLUE,4)
        rect(69+cut,y+4,1784-cut,76,PLUM,4)
        text(1840,y+42,f"{b:,} "+("edits lost" if i==0 else "patches to review"),34,WHITE,"b","rm")
    for i,(c,msg) in enumerate([(BLUE,"A saves first"),(PLUM,"B claims first")]):
        dot(86+403*i,701,13,c)
        text(118+403*i,701,msg,30,INK,"b")
    text(66,805,"The split can change on rerun. These counts are not production failure rates.",36,INK,"b")


MERGE_RUN = json.loads((HERE/"merge/runs.json").read_bytes())
MERGE = {(c["case"],c["policy"],c["first"]):c for c in MERGE_RUN["orders"]}
TASKS = {c["name"]:c for c in MERGE_RUN["scenarios"]}
EDIT_LABELS = {"disjoint":"Separate keys","identical":"Same value","opposite":"Opposite values",
               "delete_edit":"Delete vs. edit","exclusive":"Shared rule"}


def totals(name,policy):
    return {k:sum(int(r[k]) for r in MERGE_ROWS if r["case"]==name and r["policy"]==policy)
            for k in ("runs","staged","auto_checks","merged","already_applied","pending_review",
                      "lost_accepted_edits","both_intents_present","rule_violations")}


with (HERE/"merge/orders.csv").open(encoding="utf8") as f:
    MERGE_ROWS=list(csv.DictReader(f))


def verify_merge():
    assert MERGE_RUN["repetitions_per_cell"]==N and len(MERGE)==len(MERGE_ROWS)==20
    for row in MERGE_ROWS:
        cell=MERGE[row["case"],row["policy"],row["first"]]
        assert int(row["runs"])==cell["runs"]>0
        trace=cell["example"]
        assert int(row["pending_review"])==cell["runs"]*trace["pending_review"]
        assert trace["events"][2]["worker"]==cell["first"]
    for name in EDIT_LABELS:
        base,auto=(totals(name,k) for k in ("fenced","owner_merge"))
        assert base["runs"]==auto["runs"]==auto["auto_checks"]==base["pending_review"]==N
        assert not auto["lost_accepted_edits"] and not auto["rule_violations"]
        clear=name in ("disjoint","identical")
        assert auto["pending_review"]==(0 if clear else N)
        assert auto["both_intents_present"]==(N if clear else 0)
    assert totals("disjoint","owner_merge")["merged"]==totals("identical","owner_merge")["already_applied"]==N


def settings_text(file):
    return [f"{k} = {file[k]}" for k in sorted(file)] or ["# empty"]


def merge_scene(step):
    c=TASKS["disjoint"]
    events=MERGE["disjoint","owner_merge","A"]["example"]["events"]
    title(["What if the owner can merge?","Keep the stale write out. Keep its patch.",
           "Does the patch touch B's setting?","B commits the combined settings."][step],
          "GO    /    OWNER-MEDIATED MERGE",("Disjoint keys",GREEN,MINT))
    for i,(h,code,col,shade) in enumerate([
            ("Base at checkout",settings_text(c["base"])[0],GRAY,PAPER),
            ("A's staged patch","+ "+settings_text(c["proposed_a"])[0],BLUE,ICE),
            ("B's current file",settings_text(events[3]["stored"])[0],PLUM,VIOLET)]):
        x=67+i*602
        on=i==step if step<3 else False
        rect(x,241,580,221,shade if on else WHITE,12,col if on else RULE,4 if on else 2)
        text(x+36,299,h,32,col,"b")
        text(x+36,389,code,41,INK,"c")
    for i in range(3):
        x=357+602*i
        line(x,463,x,512,958,512,958,558,color=GRAY,width=3)
    rect(66,557,1788,272,INK,14)
    text(110,620,"settings.py    /    revision "+str(events[4 if step==3 else 3]["revision"]),31,MUTE,"c")
    for i,s in enumerate(settings_text(events[4 if step==3 else 3]["stored"])):
        text(110,705+i*65,s,44,art.AQUA,"c")
    line(768,593,768,788,color="#486379",width=2)
    text(831,638,["HUMAN REVIEW QUEUE","PATCH STAGED","CHECK BOTH KEYS","OWNER AND REVISION RECHECKED"][step],
         28,art.AQUA if step==3 else art.ORANGE,"b")
    text(831,731,["4,096 pending before automation","A cannot write with claim 1","CACHE is absent; RETRY is unchanged",
                    "Both edits present. No review."][step],40,WHITE,"b",width=957)
    text(67,864,"The merge is an extra operation by B. Its service time is not modeled.",26,GRAY)


def conflict_scene(step):
    name=["opposite","exclusive"][step]
    c=TASKS[name]
    trace=MERGE[name,"owner_merge","A"]["example"]
    title(["One key. Two incompatible values.","Different keys can still conflict."][step],
          "GO    /    NEGATIVE CONTROL",("Human review",ORANGE,GOLD))
    for j,k in enumerate("AB"):
        x=66+j*915
        col=BLUE if j==0 else PLUM
        rect(x,240,871,242,WHITE,12,RULE)
        art.robot(x+110,360,k,1.1)
        text(x+218,312,["A proposes","B has committed"][j],33,col,"b")
        text(x+218,412,settings_text(c["proposed_"+k.lower()])[0],46,INK,"c")
    rect(66,524,1786,119,GOLD,12)
    text(960,583,["Both changed CACHE from absent to different values.",
                  "Example rule: FAST and SAFE cannot both be true."][step],39,ORANGE,"b","mm")
    rect(66,684,1786,156,INK,12)
    text(122,759,"File unchanged:",35,MUTE,"b")
    text(468,759,settings_text(trace["events"][-1]["stored"])[0],41,art.AQUA,"c")
    text(1794,759,"A's patch stays in review",39,art.ORANGE,"b","rm")


def merge_table(step):
    title(["Separate keys: 4,096 reviews cleared","Same value: no second write needed",
           "Three kinds of conflict still need review","What did the automatic check buy?"][step],
          "GO    /    FINAL OUTCOMES",("4,096 per cell",BLUE,ICE))
    for i,(x,h) in enumerate(zip((92,722,1090,1422,1740),
                    ("EDIT TYPE","REVIEWS BEFORE","REVIEWS AFTER","BOTH PRESENT","LOST"))):
        text(x,248,h,26,GRAY,"b","lm" if not i else "mm")
    for j,(k,h) in enumerate(EDIT_LABELS.items()):
        y=336+91*j
        selected=(step==j and step<2) or (step==2 and j>=2)
        rect(66,y-40,1788,81,(MINT if j<2 else GOLD) if selected else WHITE,9,RULE)
        text(93,y,h,34,INK,"b")
        base,auto=(totals(k,p) for p in ("fenced","owner_merge"))
        for x,val,col in [(722,base["pending_review"],GRAY),(1090,auto["pending_review"],ORANGE if j>1 else GREEN),
                          (1422,auto["both_intents_present"],INK),(1740,auto["lost_accepted_edits"],GREEN)]:
            text(x,y,f"{val:,}",40,col,"h","mm")
    text(67,791,["Both edits survived in every separate-key trial. No human reviews remained.",
                 "The file already had the requested value. Its revision did not change.",
                 "The guard rejects A's write first. A conflict leaves the file intact.",
                 "One extra check per patch. No estimate of labor or latency saved."][step],35,INK,"b")
    text(67,855,"Both present = both requested settings satisfied. Lost = accepted changes later erased.",27,GRAY)


def verify():
    verify_merge()
    assert STUDY["matched"]==art.DATA["runs"] and len(ORDERS)==10 and N==4096
    with (HERE/"contention/orders.csv").open(encoding="utf8") as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==10
    for row in rows:
        cell=ORDERS[row["test"],row["policy"],row["first"]]
        assert cell["count"]==int(row["runs"])>0
        r=cell["example"]
        for key,field in [("lost_edits","accepted_but_overwritten"),("review","review")]:
            assert int(row[key])==cell["count"]*len(r[field])
    for test in ("handoff","publish"):
        for p in REPORT:
            sub=[r for r in rows if r["test"]==test and r["policy"]==p]
            assert sum(int(r["runs"]) for r in sub)==N
            if test=="publish":
                assert sum(int(r["lost_edits"]) for r in sub)==(N if p=="timeout" else 0)
                assert sum(int(r["review"]) for r in sub)==(N if p=="fenced" else 0)
                assert sum(int(r["total_wait_ticks"]) for r in sub)==N*(6 if p=="proof_only" else 4)
    assert REPORT["proof_only"]["blocked"]==5
    assert len(BATCH)==39 and len(SCORES)==8
    assert [r["case"] for r in SCORES if r["lost"]]==[7,8,10,11]
    assert RUN[T].result["lost"]=="A" and RUN[R].result["lost"]=="B"
    assert RUN[T].result["old_grant_matching_base"]==1
    assert RUN[G].result["review"]=="A" and RUN[G].snapshot(7)[2]==["B"]
    assert RUN[T].snapshot(6)[2]==["A"] and RUN[T].snapshot(7)[2]==["B"]
    assert RUN[R].snapshot(7)[2]==["B"] and RUN[R].snapshot(8)[2]==["A"]
    for p,vals in [("fenced",(13,25,4,4,0,6)),("timeout",(13,25,0,4,6,0))]:
        assert tuple(REPORT[p][k] for k in ("sessions","write_attempts","error_receipts",
            "no_receipt","lost_edits","review"))==vals
    assert sum(bool(r["unanswered"] and r["review"]) for r in BATCH)==2


@lru_cache(maxsize=3)
def base(idx,tick):
    scene,step,caption=CUES[idx]
    img=art.canvas()
    if scene in RUN:
        playback(RUN[scene],tick,idx)
    elif scene=="hook":
        hero()
    elif scene=="merge":
        merge_scene(step)
    elif scene=="conflict":
        conflict_scene(step)
    elif scene=="outcomes":
        merge_table(step)
    elif scene=="intro":
        explain(step)
    elif scene=="join":
        join(step)
    elif scene in ("matched","publish"):
        comparison(scene,step)
    elif scene=="contest":
        contest(step,tick)
    elif scene=="handoff":
        handoff(step)
    elif scene=="rates":
        order_counts()
    else:
        raise ValueError(scene)
    art.footer(caption)
    return img


def frame(idx,t,global_pos):
    scene,end,_=CUES[idx]
    if scene in RUN:
        start=CUES[idx-1][1] if CUES[idx-1][0]==scene else {T:0,R:5,G:4}[scene]
        frac=art.smooth(t/{4:.34,5:.19,7:.27,11:.43,12:.26,14:.25,15:.22}.get(idx,.36))
        point=start+(end-start)*frac
        tick=int(point)
        img=art.canvas(base(idx,tick).copy())
        for i in range(9):
            x=118+210*i
            if i<8:
                line(x,870,x+210,870,color=RULE,width=5)
                line(x,870,x+210*max(0,min(1,point-i)),870,color=BLUE,width=5)
            dot(x,870,8,BLUE if i<=point else GRAY)
        dot(118+point*210,870,15,BLUE)
        dot(118+point*210,870,6,WHITE)
        # Activity on each lane reflects only emitted operations; a received
        # publication stays visible after an overwrite by the other agent.
        for j,k in enumerate("AB"):
            action=RUN[scene].actions[k][1]
            when=second(action["end_time"])
            if end==when and start<when:
                x=65+911*j+439
                if tick<when and point>when-.96:
                    dot(x,602+(point-when+.96)*23,10,BLUE if not j else PLUM)
                if tick==when and t<.55:
                    dot(x,613,10,ORANGE if action["errored"] else GREEN)
    elif scene=="contest":
        phase=0 if end==0 else int(t>=.28)+int(t>=.66)
        img=art.canvas(base(idx,phase).copy())
        if end:
            _,events=race_log(end)
            for n,at in enumerate((.28,.66)):
                u=(t-at+.22)/.22
                if 0<=u<=1:
                    actor=events[n][1]
                    y=330 if actor=="A" else 556
                    x=662+462*art.smooth(u)
                    y+=(443-y)*max(0,min(1,(x-1023)/52))
                    dot(x,y,16,BLUE if actor=="A" else PLUM)
                    dot(x,y,7,WHITE)
    else:
        img=art.canvas(base(idx,0).copy())
        if scene=="hook" or scene=="intro" and end==0:
            for j in range(2):
                dot(502+j*911,579+47*((t*2+j*.22)%1) if scene=="hook" else 661+24*(t*2%1),
                    10,BLUE if j==0 else PLUM)
        if scene=="join":
            for j in range(2):
                x=65+911*j+470
                dot(x,575+22*(t*3%1),8,BLUE if j==0 else PLUM)
        if scene in ("publish","matched"):
            dot(80,370+139*min(2,int(art.smooth(t)*3)),9,BLUE)
        if scene=="merge" and end<3:
            start=357+602*end
            col=(GRAY,BLUE,PLUM)[end]
            s=art.smooth(t/.7)
            x=start+(958-start)*max(0,min(1,(s-.2)/.6))
            y=463+49*min(1,s/.2)+46*max(0,(s-.8)/.2)
            dot(x,y,12,col)
            dot(x,y,5,WHITE)
    rect(0,1072,global_pos*1920,8,art.AQUA)
    return img


def settings_poster():
    poster=art.canvas()
    merge_scene(3)
    rect(0,0,1920,216,PAPER)
    text(66,61,"GO    /    TWO CONCURRENT CODING AGENTS",28,BLUE,"b")
    text(66,151,"4,096 pending reviews to zero",62,INK,"h")
    label(1390,149,"DISJOINT KEYS ONLY",GREEN,MINT,456)
    return poster


def render_movie(preview, cues, draw, poster, title):
    spans=art.soundtrack()
    total=spans[-1][1]
    print("frames",total,"seconds",total/FPS,flush=True)
    subs=[]
    for i,(start,end) in enumerate(spans):
        name,step,words=cues[i]
        print(i,name,art.stamp(start),flush=True)
        subs.append(f"{i+1}\n{art.stamp(start)} --> {art.stamp(end)}\n"+words.replace(" | ","\n"))
    if preview:
        sheet=Image.new("RGB",(1600,225*math.ceil(len(spans)/4)),WHITE)
        for i,(a,b) in enumerate(spans):
            for t in [.01,.22,.92]:
                im=draw(i,t,(a+(b-a)*t)/total)
            im.save(CACHE/f"still{i}.png")
            sheet.paste(im.resize((400,225),Image.Resampling.LANCZOS),((i%4)*400,(i//4)*225))
        sheet.save(CACHE/"overview.png")
        return
    STEM.with_suffix(".srt").write_bytes(("\n\n".join(subs)+"\n").encode())
    poster().crop((0,0,1920,900)).resize((1280,600),Image.Resampling.LANCZOS).save(STEM.with_suffix(".png"))
    start=time.perf_counter()
    cmd=["ffmpeg","-v","error","-nostdin","-y","-f","rawvideo","-pix_fmt","rgb24",
         "-s","1920x1080","-r",str(FPS),"-i","-","-i",str(CACHE/"voice.wav"),
         "-c:v","libx264","-pix_fmt","yuv420p","-preset","veryfast","-threads","6",
         "-crf","17","-g","48","-c:a","aac","-b:a","144k","-af",
         f"loudnorm=I=-16:LRA=8:TP=-1.5,aresample=48000,atrim=end_sample={total*48000//FPS}",
         "-ar","48000","-t",f"{total/FPS:.8f}","-movflags","+faststart","-metadata",
         "title="+title,str(STEM.with_suffix(".mp4"))]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for i,(a,b) in enumerate(spans):
            for f in range(a,b):
                proc.stdin.write(draw(i,(f-a)/(b-a),f/total).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("FFmpeg failed")
    print("Render and mux:",round(time.perf_counter()-start,2),"seconds")


def main():
    CACHE.mkdir(exist_ok=True)
    cli = argparse.ArgumentParser()
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--voice", type=Path)
    mode.add_argument("--preview", action="store_true")
    mode.add_argument("--render", action="store_true")
    args = cli.parse_args()
    if args.voice:
        art.synthesize(args.voice)
    else:
        verify()
        render_movie(args.preview,CUES,frame,settings_poster,MOVIE_TITLE)


if __name__ == "__main__":
    main()
