"""Narrate and animate the retained two-agent replays. Run beside results.json."""
import argparse
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".film"
VIDEO = ROOT / "coding-agent-claims"
DATA = json.loads((ROOT / "results.json").read_text())
FPS = 24
SR = 24000
VOICE = "af_heart"
SPEED = 1.0

# The last field gives the end tick for the replay segment, not elapsed seconds.
# Split long spoken lines with | for the on-screen captions.
CUES = [
    ("open", 0, "Two coding agents edit the same file. | Both get a success message. So why does one change disappear?"),
    ("timeout", 1, "The first agent starts with an empty file and adds a line to enable caching. | The second agent wants to turn on retries."),
    ("timeout", 5, "The first agent goes quiet. At tick five, its claim expires. | The second agent starts from the same empty file."),
    ("timeout", 7, "At tick seven, the second agent saves. | Look at the retry setting on the right."),
    ("timeout", 8, "One tick later, the first agent saves its old copy over the entire file. | Retries are gone."),
    ("timeout", 10, "A tester might find the missing change later. | Neither writer was told there was a conflict."),
    ("proof_only", 5, "Rewind. What if we wait for confirmation instead? | At tick five, the second agent stays in line."),
    ("proof_only", 8, "At tick eight, the first write is confirmed. | Now the second agent can read the new file."),
    ("proof_only", 10, "Both lines survive. | But the second agent waited seven ticks to start, instead of four."),
    ("outage", 4, "Now change the timing. The first write succeeds at tick four, | but its receipt never arrives."),
    ("outage", 12, "The file has changed. The coordinator still has no confirmation. | At the end of the replay, the second agent is still waiting."),
    ("fenced", 5, "Let's try queue-aware coordination on the original schedule. | Keep the timeout, but give each new owner a higher claim number."),
    ("fenced", 7, "The shared file accepts a write only if the claim number | and the file revision both match, in one operation."),
    ("fenced", 8, "Here comes the late write. Claim one is no longer current. | The file keeps the retry setting."),
    ("fenced", 10, "The cache patch goes to review. | We stopped an overwrite, but the patch still needs to be reconciled and tested."),
    ("grid", 0, "We ran thirteen synthetic schedules per policy. | Each column is the same timing case across all three rows."),
    ("grid", 1, "Timeout alone lost six accepted edits. | Waiting for confirmation left the second agent blocked in five cases."),
    ("grid", 2, "With the guard, those six overwrites became six patches awaiting review. | No accepted edits were lost in this set."),
    ("wait", 0, "The two timeout policies both totaled forty eight ticks of waiting. | Waiting for confirmation totaled a hundred and three."),
    ("wait", 1, "That clock stops at the start of work, or at tick twelve. | It doesn't count time spent reviewing a patch."),
    ("cost", 0, "Without a guard, a test may expose the missing line after the fact. | Someone has to trace the failure back to the overwrite."),
    ("cost", 1, "With a guard, the conflict is visible before publication. | Someone still has to merge the patch and run the relevant tests."),
    ("cost", 2, "The risk shifts from a hidden bug to a backlog of patches. | We counted review requests, not testing hours or dollars."),
    ("end", 0, "One test to keep: after a handoff, try writing with the old claim. | Can it still change the shared file?"),
    ("end", 1, "A timeout can let another agent start. | The destination must decide whose work can be published."),
]


def say_path(text):
    key = hashlib.sha256(f"{VOICE}/{SPEED}/{text}".encode()).hexdigest()[:16]
    return CACHE / f"{key}.npy"


def synthesize(assets):
    os.environ["ONNX_PROVIDER"] = "CPUExecutionProvider"
    from kokoro_onnx import Kokoro
    engine = Kokoro(str(assets / "kokoro-v1.0.onnx"), str(assets / "voices-v1.0.bin"))
    for i, (_, _, line) in enumerate(CUES):
        file = say_path(line)
        if file.exists():
            continue
        pcm, sr = engine.create(line.replace(" | ", " "), voice=VOICE, speed=SPEED, lang="en-us")
        assert sr == SR and len(pcm) > sr and np.isfinite(pcm).all()
        np.save(file, pcm)
        print(i, round(len(pcm)/sr, 2), flush=True)


W, H = 1920, 1080
INK, GRAY, PAPER, BORDER = "#122637", "#4b6172", "#f3f6f8", "#d0dce2"
BLUE, TEAL, RED, AMBER = "#245cd5", "#087b67", "#c1393e", "#a65410"
ICE, MINT, PINK, GOLD, WHITE = "#e3edff", "#d8f4e9", "#fee5e3", "#ffeed4", "#ffffff"
AQUA, SKY, ORANGE = "#78f0c0", "#87bdff", "#ffbb70"
NAMES = {"timeout": "Timeout alone", "proof_only": "Wait for confirmation", "fenced": "Queue-aware guard"}
SCENE = {"timeout": ("01", "A timeout releases the claim"),
         "proof_only": ("02", "Wait for a confirmed write"),
         "outage": ("02", "What if the receipt never arrives?"),
         "fenced": ("03", "Queue-aware guard: check the claim and revision")}
SUMMARY = DATA["summary"]
ROWS = {p: [r for r in DATA["runs"] if r["policy"] == p] for p in NAMES}
EXAMPLE = {p: next(r for r in rows if r["a_write_attempt_tick"] == 8 and r["a_response_tick"] == 8)
           for p, rows in ROWS.items()}
EXAMPLE["outage"] = next(r for r in ROWS["proof_only"] if r["a_write_attempt_tick"] == 4 and r["a_response_tick"] is None)
CODE = {"A": "CACHE = True", "B": "RETRY = True"}
FONTS = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"


@lru_cache(None)
def font(size, family="r"):
    return ImageFont.truetype(str(FONTS / {
        "r": "segoeui.ttf", "b": "segoeuib.ttf", "h": "seguibl.ttf",
        "m": "consola.ttf", "c": "consolab.ttf",
    }[family]), size)


def text(x, y, msg, size, color=INK, style="r", anchor="lm", width=None):
    f = font(size, style)
    if width:
        while f.getlength(msg) > width:
            size -= 1
            f = font(size, style)
        assert size >= 21, msg
    box = pen.textbbox((x,y), msg, font=f, anchor=anchor)
    assert box[0] >= 0 and box[2] < W and box[1] >= 0 and box[3] <= H, (msg, box)
    pen.text((x, y), msg, font=f, fill=color, anchor=anchor)


def rect(x,y,w,h,fill,r=0,outline=None,stroke=2):
    pen.rounded_rectangle((x,y,x+w,y+h), r, fill, outline, stroke)


def line(*pts, color=BORDER, width=3):
    pen.line(pts, color, width, joint="curve")


def dot(x, y, r, color):
    pen.ellipse((x-r,y-r,x+r,y+r),color)


def label(x,y,msg,fg,bg,width=None):
    w = width or int(font(25,"b").getlength(msg))+38
    rect(x,y-23,w,46,bg,8)
    text(x+w/2,y-1,msg,25,fg,"b","mm",w-15)


def smooth(t):
    t = max(0, min(1, t))
    return t*t*(3-2*t)


def robot(x,y,who,s=1,blink=False):
    # Original two-colour terminal mascots. Each has its own antenna and sight.
    a = who == "A"
    base, light = (BLUE,ICE) if a else (TEAL,MINT)
    def box(i,j,w,h,c,r):
        rect(x+i*s,y+j*s,w*s,h*s,c,r*s)
    def disk(i,j,r,c):
        dot(x+i*s,y+j*s,r*s,c)
    box(-7,-59,14,25,INK,4)
    if a:
        disk(0,-59,9,base)
    else:
        box(-14,-64,28,12,base,5)
    box(-60,-17,120,32,base,8)
    box(-50,-42,100,82,INK,25 if a else 14)
    box(-43,-35,86,68,WHITE,19 if a else 10)
    box(-37,-26,74,45,INK,17 if a else 8)
    for i in (-15,15):
        box(i-5,-14 if not blink else -4,10,20 if not blink else 4,SKY if a else AQUA,4)
    box(-31,23,62,6,light,3)
    box(-39,44,78,18,base,9)
    box(-14,50,28,6,WHITE,2)


def header(sub, title):
    rect(0,0,W,900,PAPER)
    for j in range(3):
        rect(72+j*14,43-j*5,9,21+j*5,BLUE if j < 2 else TEAL,3)
    text(132,48,"RAVI BAJAJ    /    QUEUE LAB",26,INK,"b")
    text(1846,48,"SYNTHETIC REPLAY     /     "+sub,25,GRAY,"b","rm")
    line(72,92,1848,92,width=2)
    text(72,164,title,62,INK,"h",width=1500)


def intro(t):
    header("CODING AGENTS", "")
    text(74,240,"Two agents.",101,INK,"h")
    text(74,356,"One shared file.",101,INK,"h")
    text(78,499,"What happens when a claim expires",45,GRAY)
    text(78,560,"before the first writer stops?",45,GRAY)
    label(78,724,"13 MATCHED SCHEDULES",BLUE,ICE)
    label(456,724,"3 CLAIM POLICIES",TEAL,MINT)
    for i,who in enumerate("AB"):
        x = 1210+i*425
        c = BLUE if not i else TEAL
        line(x,360,x,434,1422,434,1422,506,color=c,width=6)
        dot(x,367+67*(t*2%1),10,c)
        robot(x,262,who,1.39,0.73 < (t*2+i*.21)%1 < .76)
        text(x,146,"AGENT "+who,27,c,"b","mm")
    rect(1060,493,725,293,INK,22)
    text(1110,549,"settings.py",33,WHITE,"c")
    line(1105,591,1733,591,color="#385061")
    for j,who in enumerate("AB"):
        text(1110,646+j*76,f"+  {CODE[who]}",46,[SKY,AQUA][j],"c")
        text(1728,646+j*76,who,31,[SKY,AQUA][j],"c","rm")


def timeline(tick):
    text(74,797,"TICK",24,GRAY,"b")
    for k in range(13):
        x = 244+130*k
        if k < 12:
            line(x,800,x+130,800,color=BORDER,width=6)
            if tick >= k:
                line(x,800,x+130*min(tick-k,1),800,color=BLUE,width=6)
        dot(x,800,9,BLUE if tick>=k else "#adbfcb")
        text(x,846,str(k),28,INK if tick >= k else GRAY,"c","mm")
    if tick>=0:
        dot(244+130*tick,800,17,BLUE)
        dot(244+130*tick,800,7,WHITE)
    text(894,754,"TIMEOUT",22,GRAY,"b","mm")


def snap(mode, now):
    events = [e for e in EXAMPLE[mode]["trace"] if e[0] <= now]
    grant = next((e for e in events if e[2] == "granted epoch 2"),None)
    writes = [e for e in events if e[2] == "published"]
    edits = [e[1] for e in writes]
    saved = writes[-1][-1] if writes else []
    rejected = any(e[2].startswith("rejected") for e in events)
    lost = set(edits)-set(saved)
    return grant,writes,edits,saved,rejected,lost


def agent(y,who,state,base,paused=False,alarm=False):
    a = who == "A"
    c,bg = (BLUE,ICE) if a else (TEAL,MINT)
    rect(74,y,682,206,WHITE,16,BORDER)
    rect(74,y+22,8,162,c,3)
    robot(171,y+105,who,1.02)
    text(272,y+45,"Agent "+who,35,INK,"b")
    if base is not None:
        text(719,y+46,"base r"+str(base),25,GRAY,"c","rm")
    text(271,y+106,"+ "+CODE[who],39,c,"c")
    text(273,y+164,state,28,RED if alarm else AMBER if paused else GRAY,"b",width=462)


def replay_panel(mode, tick):
    number,ttl = SCENE[mode]
    header("POLICY "+number+" / 03",ttl)
    text(1847,164,"TICK "+f"{tick:02}",37,BLUE,"c","rm")
    grant,writes,edits,saved,rejected,lost = snap(mode,tick)
    guarded = mode=="fenced"
    wait = mode in ("proof_only","outage")
    if rejected:
        s1 = "Old claim rejected"
    elif mode=="outage" and tick>=4:
        s1 = "Saved; no receipt delivered"
    elif "A" in edits:
        s1 = "Write accepted"
    elif grant:
        s1 = "Still editing under claim 1"
    else:
        s1 = "Editing a private copy"
    s2 = ("Write accepted" if "B" in edits else "Editing a private copy" if grant
          else "Waiting for the claim" if tick>=1 else "Arrives at tick 1")
    agent(272,"A",s1,0,mode=="outage" and tick>=4,rejected)
    agent(503,"B",s2,grant[-1] if grant else None,not grant and tick>=1)
    for y in (375,606):
        line(756,y,819,y,color="#8398a5",width=4)
    line(819,375,819,606,color="#8398a5",width=4)
    line(819,491,1257,491,color="#8398a5",width=4)
    pen.polygon([(1245,479),(1262,491),(1245,503)],"#8398a5")
    rect(875,354,313,274,WHITE,14,BORDER)
    text(1032,397,"CLAIM OWNER",24,GRAY,"b","mm")
    owner = "B" if grant else "A"
    text(1032,470,"Agent "+owner,43,TEAL if grant else BLUE,"h","mm")
    text(1032,523,"Claim "+("2" if grant else "1"),28,INK,"c","mm")
    label(890,584,"Guard active" if guarded else "Receipt required" if wait else "Timer only",
          TEAL if guarded else AMBER if wait else BLUE,MINT if guarded else GOLD if wait else ICE,281)
    text(1032,299,("Late write blocked" if rejected else "Old write accepted" if lost else
                     "No receipt" if mode=="outage" and tick>=4 else
                     "Timer ignored" if wait and tick>=5 and not grant else
                     "Claim transferred" if grant else "First claim"),27,
         RED if lost else AMBER if rejected or (wait and not grant and tick>=4) else GRAY,"b","mm")
    rect(1263,272,584,296,INK,16)
    text(1301,327,"settings.py",32,WHITE,"c")
    text(1807,327,"r"+str(len(writes)),30,WHITE,"c","rm")
    line(1300,375,1808,375,color="#445b6b")
    if not saved:
        text(1301,459,"# empty file",37,"#b0c1d0","m")
    for j,who in enumerate(saved):
        text(1302,434+73*j,str(j+1),26,"#b0c1d0","c")
        text(1357,434+73*j,CODE[who],41,SKY if who=="A" else AQUA,"c")
    if lost:
        detail,sub,fg,bg = "Retry line disappeared","Both writes were accepted.",RED,PINK
    elif rejected:
        detail,sub,fg,bg = "1 patch for review","Cache still needs integration.",AMBER,GOLD
    elif len(saved)==2:
        detail,sub,fg,bg = "Both changes saved","The second copy included both lines.",TEAL,MINT
    elif mode=="outage" and writes:
        detail,sub,fg,bg = "Receipt missing","B is blocked at tick 12." if tick==12 else "B still needs confirmation.",AMBER,GOLD
    elif saved:
        detail,sub,fg,bg = "One change saved","Retry is in the file." if saved==["B"] else "Cache is in the file.",TEAL,MINT
    else:
        detail,sub,fg,bg = "Nothing published yet","Private edits are not shared.",INK,"#e2e9ee"
    rect(1263,587,584,122,bg,12)
    text(1297,623,detail,32,fg,"b",width=520)
    text(1297,672,sub,27,INK,width=520)
    text(1032,682,("B waited "+str(grant[0]-1)+" ticks" if grant else
                   "B waiting: 1 tick" if tick==2 else
                   "B waiting: "+str(tick-1)+" ticks" if tick>=1 else "Queue empty"),27,INK,"b","mm")


def grid(step):
    header("13 MATCHED SCHEDULES", "Where did the conflicts go?")
    text(74,254,"Each column replays one timing case. The last column is a crash before writing.",32,GRAY)
    start, pitch = 557, 78
    text(74,344,"CLAIM POLICY",25,GRAY,"b")
    text(1790,344,"CASES",25,GRAY,"b","mm")
    for j in range(13):
        text(start+j*pitch+31,344,f"{j+1:02}",25,GRAY,"c","mm")
    for i,p in enumerate(NAMES):
        y = 431+i*121
        rect(72,y-53,1776,106,WHITE,10,BORDER)
        text(101,y,NAMES[p],34,INK,"b",width=423)
        count = 0
        for j, row in enumerate(ROWS[p]):
            x = start+j*pitch
            if row["accepted_but_overwritten"]:
                bg,fg,tag = PINK,RED,"L"
            elif row["b_blocked"]:
                bg,fg,tag = "#ebe4fc","#6c42a5","B"
            elif row["review"]:
                bg,fg,tag = GOLD,AMBER,"R"
            else:
                bg,fg,tag = "#e8edf1",GRAY,"."
            count += tag!="."
            rect(x,y-32,63,64,bg,8)
            if step==2 and i in (0,2) and tag!=".":
                rect(x,y-32,63,64,None,8,fg,3)
            if tag==".":
                dot(x+31,y,5,"#78909d")
            else:
                text(x+31,y-1,tag,33,fg,"c","mm")
        text(1787,y,str(count),45,[RED,"#6c42a5",AMBER][i],"h","mm")
    if step==1:
        rect(72,378,1776,106,None,10,RED,3)
        rect(72,499,1776,106,None,10,"#6c42a5",3)
    for x,tag,msg,fg,bg in [(74,"L","Lost edit",RED,PINK),(412,"B","B blocked at tick 12","#6c42a5","#ebe4fc"),
                            (933,"R","Patch to review",AMBER,GOLD),(1404,".","None of these",GRAY,"#e8edf1")]:
        rect(x,786,51,51,bg,7)
        if tag==".":
            dot(x+25,812,5,GRAY)
        else:
            text(x+25,809,tag,30,fg,"c","mm")
        text(x+70,810,msg,29,INK,"b")


def waits(step,progress):
    header("QUEUEING COST", "How long did Agent B wait to start?")
    text(74,251,"Total waiting time across 13 schedules, in simulation ticks",32,GRAY)
    for j,pol in enumerate(NAMES):
        y=386+j*143
        text(74,y,NAMES[pol],36,INK,"b",width=438)
        n=SUMMARY[pol]["total_b_wait_ticks_capped"]
        factor=smooth(progress*2.3) if not step else 1
        rect(552,y-30,1110,60,"#e2e9ee",5)
        rect(552,y-30,10*n*factor,60,[BLUE,"#7751b6",TEAL][j],5)
        text(1801,y,str(n),46,INK,"c","rm")
    line(74,758,1846,758)
    text(75,819,("Excluded: merging, retesting and time to finish the task." if step else
                 "We stop counting at grant or tick 12, whichever comes first."),35,AMBER if step else GRAY,"b")


def costs(step):
    header("TESTING AND INTEGRATION", "Who has to resolve the conflict?")
    text(74,252,"The first column is measured. The next steps are examples of work a team might face.",31,GRAY)
    for x,head in [(74,"OBSERVED IN REPLAY"),(700,"POSSIBLE FOLLOW-UP"),(1300,"POSSIBLE TESTS")]:
        text(x,347,head,25,GRAY,"b")
    for j,fields in enumerate([
        (str(SUMMARY["timeout"]["lost_accepted_edits"])+" lost edits","Timeout alone","Recover the missing line","Trace two accepted writes","Check for regressions","Did the retry setting survive?"),
        (str(SUMMARY["fenced"]["rejected_for_review"])+" patches to review","Queue-aware guard","Reconcile the patch","Apply it to the current file","Retest both changes","Can the old owner still write?")]):
        y=403+193*j
        c,bg=(RED,PINK) if not j else (AMBER,GOLD)
        for col,x in enumerate([74,700,1300]):
            rect(x,y,540,151,bg if not col else WHITE,14,BORDER if col else None)
            text(x+28,y+50,fields[col*2],36,c if not col else INK,"b",width=480)
            text(x+28,y+105,fields[col*2+1],27,GRAY,"r",width=480)
            if col<2:
                line(x+555,y+75,x+589,y+75,color=GRAY,width=4)
                pen.polygon([(x+583,y+64),(x+599,y+75),(x+583,y+86)],GRAY)
        if j==step:
            rect(74,y,540,151,None,14,c,3)
    text(74,826,"No estimate of engineer hours, dollar savings or review capacity.",32,INK,"b")


def endscreen(step):
    header("REGRESSION CASE", "Can the old owner still write?")
    for i,(tick,word,meaning) in enumerate([("05","Transfer claim","B gets claim 2"),("07","Publish B","Retry is enabled"),
                                           ("08","Replay A","Reject claim 1")]):
        x=330+625*i
        if i<2:
            line(x,428,x+625,428,color="#b3c4cc",width=7)
        dot(x,428,78,[BLUE,TEAL,AMBER][i])
        text(x,424,tick,59,WHITE,"c","mm")
        text(x,560,word,40,INK,"b","mm")
        text(x,625,meaning,30,GRAY,"r","mm")
    rect(73,723,1774,123,INK,14)
    text(960,781,("A new claim can permit a start. Only a current claim can publish." if step else
                  "Expected: the file stays unchanged and the old patch goes to review."),39,WHITE,"b","mm",1690)


def soundtrack():
    # Each caption contains one narrated cue. Start each cue on a frame boundary.
    chunks,spans=[],[]
    elapsed=0
    per=SR//FPS
    for idx,(scene,step,words) in enumerate(CUES):
        pcm = np.load(say_path(words))
        pcm = pcm / max(.01, np.max(abs(pcm))) * .84
        before = 8 if idx==0 else 3
        after = 25 if idx==len(CUES)-1 else 12 if CUES[idx+1][0]!=scene else 6
        length=before+math.ceil(len(pcm)/per)+after
        spans.append((elapsed,elapsed+length))
        elapsed+=length
        chunks.append(np.pad(pcm,(before*per,length*per-before*per-len(pcm))))
    with wave.open(str(CACHE/"voice.wav"),"wb") as w:
        w.setparams((1,2,SR,0,"NONE","not compressed"))
        w.writeframes((np.concatenate(chunks)*32767).astype("<i2").tobytes())
    return spans


def stamp(frame):
    secs,ms = divmod(round(1000*frame/FPS),1000)
    minutes,secs = divmod(secs,60)
    return f"00:{minutes:02}:{secs:02},{ms:03}"


# Timings are deliberately slowed at the save and rejection events.
def tick_at(idx, t):
    mode,end,_=CUES[idx]
    start = CUES[idx-1][1] if CUES[idx-1][0]==mode else 0
    point = {1:.59,2:.35,3:.18,4:.18,6:.52,7:.15,8:.1,9:.34,10:.67,11:.64,12:.32,13:.18,14:.72}
    stop = point.get(idx,.42)
    return start + (end-start)*smooth(min(1,t/stop))


def footer(line_text):
    rect(0,900,W,180,INK)
    for n,part in enumerate(line_text.split(" | ")):
        text(960,952+59*n,part,40,WHITE,"b","mm",1740)


def canvas(img=None):
    global pen
    if img is None:
        img=Image.new("RGB",(W,H),PAPER)
    pen=ImageDraw.Draw(img)
    return img


@lru_cache(maxsize=3)
def panel(idx,key):
    mode,step,words = CUES[idx]
    img=canvas()
    if mode in SCENE:
        replay_panel(mode,key)
    elif mode=="grid":
        grid(step)
    elif mode=="cost":
        costs(step)
    elif mode=="end":
        endscreen(step)
    elif mode=="wait":
        waits(step,1)
    footer(words)
    return img


def frame(idx,t,pos):
    mode,step,words=CUES[idx]
    if mode=="open" or (mode=="wait" and step==0 and t<.45):
        img=canvas()
        if mode=="open":
            intro(t)
        else:
            waits(step,t)
        footer(words)
    elif mode in SCENE:
        tick=tick_at(idx,t)
        it=int(tick+.00001)
        img=canvas(panel(idx,it).copy())
        timeline(tick)
        for event in EXAMPLE[mode]["trace"]:
            rejected = event[2].startswith("rejected;")
            if not rejected and event[2]!="published":
                continue
            left=event[0]-tick
            if .001 < left < .99:
                u=1-left
                y=375 if event[1]=="A" else 606
                route=[(772,y),(819,y),(819,491),(859,491)]
                if not rejected:
                    if u < .68:
                        u /= .68
                    else:
                        rect(875,354,313,274,None,14,TEAL if mode=="fenced" else BLUE,4)
                        route=[(1201,491),(1245,491)]
                        u=(u-.68)/.32
                i=min(int(u*(len(route)-1)),len(route)-2)
                f=u*(len(route)-1)-i
                x,y=(a+f*(b-a) for a,b in zip(route[i],route[i+1]))
                dot(x,y,12,BLUE if event[1]=="A" else TEAL)
                dot(x,y,5,WHITE)
            if rejected and left<=0:
                rect(875,354,313,274,None,14,AMBER,4)
                dot(849,491,19,RED)
                line(839,491,859,491,color=WHITE,width=5)
                if idx==13:
                    u=smooth((t-.18)/.38)
                    line(1203,625,1242,625,color=AMBER,width=4)
                    dot(1203+39*u,625,10,AMBER)
                    rect(1263,587,584,122,None,12,AMBER,3)
    else:
        img=canvas(panel(idx,0).copy())
    rect(0,1072,W*pos,8,AQUA)
    return img


def make_movie(preview):
    # The spoken counts refer to this exact experiment, not arbitrary input.
    expected = [(6,0,0,48),(0,5,0,103),(0,0,6,48)]
    keys = ["lost_accepted_edits","blocked_at_horizon","rejected_for_review","total_b_wait_ticks_capped"]
    assert all(len(rows)==13 for rows in ROWS.values())
    assert [tuple(SUMMARY[p][key] for key in keys) for p in NAMES] == expected
    assert [bool(r["accepted_but_overwritten"]) for r in ROWS["timeout"]] == [
        bool(r["review"]) for r in ROWS["fenced"]]
    spans = soundtrack()
    total=spans[-1][1]
    print("Frames:",total,"seconds:",total/FPS,flush=True)
    srt=""
    for i,((a,b),(scene,step,words)) in enumerate(zip(spans,CUES)):
        srt+=f"{i+1}\n{stamp(a)} --> {stamp(b)}\n"+words.replace(" | ","\n")+"\n\n"
        print(i, scene, stamp(a), flush=True)
    if preview:
        sheet=Image.new("RGB",(1920,270*7),WHITE)
        for idx,(a,b) in enumerate(spans):
            img=frame(idx,.9,(.9*b+.1*a)/total)
            img.save(CACHE/f"still{idx}.png")
            sheet.paste(img.resize((480,270),Image.Resampling.LANCZOS),((idx%4)*480,(idx//4)*270))
        sheet.save(CACHE/"preview.jpg",quality=92)
        return
    VIDEO.with_suffix(".srt").write_text(srt.strip()+"\n",encoding="utf8")
    frame(0,.54,0).crop((0,0,W,900)).resize((1280,600),Image.Resampling.LANCZOS).save(VIDEO.with_suffix(".png"))
    start=time.perf_counter()
    cmd=["ffmpeg","-v","error","-nostdin","-y","-f","rawvideo","-pix_fmt","rgb24","-s","1920x1080",
         "-r",str(FPS),"-i","-","-i",str(CACHE/"voice.wav"),"-c:v","libx264","-pix_fmt","yuv420p",
         "-preset","veryfast","-threads","6","-crf","17","-g","48","-c:a","aac","-b:a","144k",
         "-af",f"loudnorm=I=-16:LRA=8:TP=-1.5,aresample=48000,atrim=end_sample={total*48000//FPS}",
         "-ar","48000","-movflags","+faststart",
         "-metadata","title=Two agents, one shared file",str(VIDEO.with_suffix(".mp4"))]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for idx,(a,b) in enumerate(spans):
            for n in range(a,b):
                img=frame(idx,(n-a)/(b-a),n/total)
                proc.stdin.write(img.tobytes())
            print("cue",idx,"elapsed",round(time.perf_counter()-start,2),flush=True)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("FFmpeg failed")
    print("Render and mux:",round(time.perf_counter()-start,2),"seconds")


def main():
    cli = argparse.ArgumentParser()
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--voice", type=Path)
    mode.add_argument("--preview", action="store_true")
    mode.add_argument("--render", action="store_true")
    args = cli.parse_args()
    CACHE.mkdir(exist_ok=True)
    if args.voice:
        synthesize(args.voice)
    else:
        make_movie(args.preview)


if __name__ == "__main__":
    main()
