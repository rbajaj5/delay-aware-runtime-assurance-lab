"""Film the retained ATIF v2.0 records, with a distinct lane for each writer."""
import argparse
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
MOVIE_TITLE = "Two green checks, one lost edit | ATIF v2.0"
FPS = art.FPS
T, G, R = "q07-timeout", "q07-fenced", "q10-timeout"
# In the trace scenes a cue advances to the indicated tick, then pauses.
CUES = [
    ("hook", 0, "Both coding agents got a success message. | So why is one of their changes missing?"),
    ("intro", 0, "These are two simulated agents editing the same file. | Each saves its entire copy, not just the line it adds."),
    ("intro", 1, "The two columns are agent trajectories in the A T I F format. | Each shows a tool call and the response the agent received."),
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
    ("cases", 0, "We tested thirteen timing cases per policy. | In eight timeout cases, both writers got success responses."),
    ("cases", 1, "Four of those eight still lost a change. | These are selected stress tests, not real world failure rates."),
    ("stats", 0, "Across all thirteen cases, timeout alone returned no write errors. | Yet six accepted edits disappeared."),
    ("stats", 1, "The guard sent six patches to review. Only four rejections | reached the agents. Two replies never arrived."),
    ("stats", 2, "No accepted edits were lost with the guard. | We counted review requests, not the hours needed to resolve them."),
    ("finish", 0, "For a dashboard, track what each agent heard | alongside what changed at the shared resource."),
    ("finish", 1, "A successful write tells you what happened at that moment. | It doesn't tell you what survived the next write."),
]
# Make the letter A audible as /eɪ/ rather than an unstressed article.
# Only the synthetic voice uses this spelling; captions retain the IDs.
art.CUES = [
    (scene, tick, line.replace("Agent A", "Agent eigh").replace("A T I F", "eigh T I F"))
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
    title("Two success messages. One missing edit." if not lesson else
          "Check what changed, not just what returned.", "AGENT TRAJECTORIES")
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
    title("Two writers, two snapshots" if not step else "Follow the two calls in each trajectory",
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
         "One ATIF session    /    Two peer trajectories    /    One shared file",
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


def cases(step):
    title("What do two successful writes predict?","TIMEOUT ALONE    /    13 SCHEDULES")
    text(66,245,"Eight runs returned success to both agents. Each column below is one of those runs.",33,GRAY)
    y0=340
    for i,t in enumerate(["Case","A’s write","B’s write","File check"]):
        text(69,y0+i*114,t,33,INK,"b")
    for j,r in enumerate(SCORES):
        x=385+j*193
        rect(x-81,301,162,447,WHITE,12,RULE)
        text(x,340,f"{r['case']:02}",36,INK,"c","mm")
        for n in [1,2]:
            mark(x,340+n*114)
        if step:
            lost=bool(r["lost"])
            rect(x-74,635,148,102,PINK if lost else MINT,9)
            text(x,683,("Lost "+r["lost"]) if lost else "Both",31,RED if lost else GREEN,"b","mm")
        else:
            text(x,682,"?",41,GRAY,"b","mm")
    text(69,822,"4 of 8 lost an accepted change. These are selected synthetic cases." if step else
         "A green check means the writer received a success response.",35,RED if step else GRAY,"b")


def metrics(step):
    title("More visible errors, fewer lost edits","ALL 13 SCHEDULES PER POLICY")
    text(69,249,"Each policy below attempted 25 writes. Count the replies separately from the file outcomes.",33,GRAY)
    cols=[("Error replies","error_receipts"),("Missing replies","no_receipt"),
          ("Lost edits","lost_edits"),("To review","review")]
    for j,(tag,_) in enumerate(cols):
        text(754+301*j,357,tag,30,GRAY,"b","mm")
    for i,(p,name) in enumerate([("timeout","Timeout alone"),("fenced","Queue-aware guard")]):
        y=473+153*i
        rect(67,y-65,1785,130,WHITE,14,RULE)
        text(106,y,name,40,INK,"b")
        for j,(_,key) in enumerate(cols):
            val = REPORT[p][key]
            x=754+301*j
            if j==2:
                rect(x-117,y-51,234,102,PINK if val else MINT,10)
            if i and j in (0,3) and step==1:
                rect(x-117,y-51,234,102,GOLD,10)
            text(x,y-4,str(val),56,(RED if val else GREEN) if j==2 else INK,"h","mm")
    text(66,786,["The error counter missed all six lost edits.",
                  "Six rejections reached the file log. Four reached the agents.",
                  "The review count does not measure effort or eventual recovery."][step],37,INK,"b")
    text(67,849,"Synthetic replay    /    The wait-for-confirmation baseline is in the accompanying study.",26,GRAY)


def verify():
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
    elif scene in ("hook","finish"):
        hero(scene=="finish")
        if scene=="finish":
            rect(65,633,1789,209,INK,14)
            text(961,696,"Reported result    +    Ordered file history",42,art.AQUA,"b","mm")
            text(961,775,"Which changes survived the next write?" if step else
                 "Compare tool replies with the final state.",44,WHITE,"b","mm")
    elif scene=="intro":
        explain(step)
    elif scene=="join":
        join(step)
    elif scene=="cases":
        cases(step)
    elif scene=="stats":
        metrics(step)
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
        if scene=="cases" and end==1 and t<.82:
            j=4+int(4*t/.82)
            rect(385+193*j-81,301,162,447,None,12,RED,4)
    rect(0,1072,global_pos*1920,8,art.AQUA)
    return img


def produce(preview):
    verify()
    spans=art.soundtrack()
    total=spans[-1][1]
    print("frames",total,"seconds",total/FPS,flush=True)
    subs=[]
    for i,(start,end) in enumerate(spans):
        name,step,words=CUES[i]
        print(i,name,art.stamp(start),flush=True)
        subs.append(f"{i+1}\n{art.stamp(start)} --> {art.stamp(end)}\n"+words.replace(" | ","\n"))
    if preview:
        sheet=Image.new("RGB",(1600,225*math.ceil(len(spans)/4)),WHITE)
        for i,(a,b) in enumerate(spans):
            for t in [.01,.22,.92]:
                im=frame(i,t,(a+(b-a)*t)/total)
            im.save(CACHE/f"still{i}.png")
            sheet.paste(im.resize((400,225),Image.Resampling.LANCZOS),((i%4)*400,(i//4)*225))
        sheet.save(CACHE/"overview.png")
        return
    STEM.with_suffix(".srt").write_bytes(("\n\n".join(subs)+"\n").encode())
    frame(0,.4,0).crop((0,0,1920,900)).resize((1280,600),Image.Resampling.LANCZOS).save(STEM.with_suffix(".png"))
    start=time.perf_counter()
    cmd=["ffmpeg","-v","error","-nostdin","-y","-f","rawvideo","-pix_fmt","rgb24",
         "-s","1920x1080","-r",str(FPS),"-i","-","-i",str(CACHE/"voice.wav"),
         "-c:v","libx264","-pix_fmt","yuv420p","-preset","veryfast","-threads","6",
         "-crf","17","-g","48","-c:a","aac","-b:a","144k","-af",
         f"loudnorm=I=-16:LRA=8:TP=-1.5,aresample=48000,atrim=end_sample={total*48000//FPS}",
         "-ar","48000","-t",f"{total/FPS:.8f}","-movflags","+faststart","-metadata",
         "title="+MOVIE_TITLE,str(STEM.with_suffix(".mp4"))]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for i,(a,b) in enumerate(spans):
            for f in range(a,b):
                proc.stdin.write(frame(i,(f-a)/(b-a),f/total).tobytes())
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
        produce(args.preview)


if __name__ == "__main__":
    main()
