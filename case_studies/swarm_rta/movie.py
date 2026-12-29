"""Render the logged ring trajectories and the two sensitivity graphs."""
import csv
from functools import lru_cache
import math
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"coding_agent_claims"/"observability"))
import trajectory_film as media
from trajectory_film import art, text, label, dot, line, rect
from trajectory_film import BLUE, GREEN, INK, GRAY, WHITE, RED, MINT, GOLD, ORANGE, ICE, PINK, RULE, PLUM

CUES=[
 ("intro",0,"If a swarm has two safety checks, will adding a third | always make it safer? Watch what changes on just one edge."),
 ("intro",1,"Each of these twenty four simulated drones moves along a ring. | We flag a run if any pair comes closer than one meter."),
 ("layout",0,"Inspired by Lurie's dynamic materials, we moved twelve strong links | around the ring, either with the gust or against it."),
 ("layout",1,"Same instantaneous spectrum. Different history. With no monitor, | the forward wave had more violations in this test."),
 ("spec",0,"Charles Martin studies the spectra of neural network weights. | Here we inspect the matrix that steers the swarm."),
 ("spec",1,"Amplify one slot and the largest singular value jumps. | But shift every input by one slot, and the whole spectrum stays put."),
 ("spec",2,"The determinant changes sign for one slot, but not for two. | Checking which input belongs to which drone caught both shifts."),
 ("graph",0,"Each dot in this Hasse diagram represents a set of monitors. | Moving up one edge switches on exactly one more check."),
 ("graph",1,"Start with two forecasts. One uses today's state. | The other first applies the commands already in the queue."),
 ("graph",2,"Now add the identity check. If a monitor trips, the swarm | queues a backup command. It cannot skip the line."),
 ("good",22,"Here the inputs shift at tick twenty two. | The right side orders backup immediately. Both sides face the same gust."),
 ("good",26,"On the left, the forecasts call for backup four ticks later. | The right side's earlier command is already taking effect."),
 ("good",30,"Watch the closest pair. On the left they cross the one meter limit. | On the right they stay just above it."),
 ("bad",30,"Now change only the seed. The outcome flips. | The extra check brings this pair just under the limit."),
 ("counts",0,"Across two hundred and fifty six matched trials, seventeen improved. | One got worse. Violations fell from twenty two to six."),
 ("counts",1,"With twice the delay, the count rose by one instead. | A single changed outcome is weak evidence about the direction of risk."),
 ("smooth",0,"Now keep the controller fixed. What if one trial changed? | The raw failure rate moves by one over two hundred and fifty six."),
 ("smooth",1,"For a log score, changing one result matters much more | when failures are rare. We add one to avoid taking the log of zero."),
 ("smooth",2,"Smooth sensitivity also looks at nearby datasets. | It keeps the largest local change after discounting it by distance."),
 ("smooth",3,"At six failures, the local change is about point one five. | The smooth bound is point four two. A nearby count of one drives it."),
 ("front",0,"What do we get for the risk? Reward time on primary control, | then subtract the share of drone time spent off target."),
 ("front",1,"At the same twenty percent risk, two mixes score very differently. | Each flight uses one policy, picked before it starts."),
 ("front",2,"Only the rising green boundary is efficient. | On the gray stretch, extra risk buys a worse score."),
 ("end",0,"A neighboring controller and a neighboring dataset answer | different questions. Neither calculation certifies a real flight."),
 ("end",1,"The diagram tells us which check changed. | The paired flights tell us who benefited, and who did not."),
]
media.CUES=CUES
art.CUES=[(k,s,words.replace("Hasse","Hah suh").replace("Lurie's","Loo ree's")) for k,s,words in CUES]
media.CACHE=art.CACHE=ROOT/".film"
media.STEM=ROOT/"one-more-check"
media.MOVIE_TITLE="One more check | Swarm runtime assurance | Ravi Bajaj"

if __name__=="__main__" and "--voice" in sys.argv:
    media.main()
    raise SystemExit

def rows(name):
    with (ROOT/name).open() as src:
        return list(csv.DictReader(src))

CLIPS={**np.load(ROOT/"edge_clips.npz"),**np.load(ROOT/"replay.npz")}
OPS=dict(np.load(ROOT/"operators.npz"))
CURVE=[r for r in rows("count_curve.csv") if float(r["beta"])==.1]
COUNTS={int(r["lag"]):r for r in rows("edges.csv") if r["layout"]=="interleave" and
        r["lower"]=="0110" and r["upper"]=="0111" and r["disturbance"]=="double" and r["fault"]=="shift"}
RESULTS={(r["layout"],r["arm"]):int(r["failures"]) for r in rows("summary.csv")
         if r["fault"]=="intact" and r["lag"]=="2"}
GOLDEN="#fbd26a"
R=48/(2*math.pi)


def header(title,section,info):
    rect(0,0,1920,86,INK)
    text(60,42,"RAVI BAJAJ    /    SWARM RTA    +    "+section,26,art.AQUA,"b")
    text(1850,42,"SYNTHETIC    /    CUDA    /    24 DRONES",24,WHITE,"b","rm")
    text(62,153,title,52,INK,"h",width=1250)
    text(1850,152,info,27,GRAY,"b","rm",510)


def band(s):
    rect(62,784,1796,81,INK,10)
    text(960,824,s,33,WHITE,"b","mm",1710)


def quad(x,y,c,r=10):
    for i in (-1,1):
        for j in (-1,1):
            line(x,y,x+i*r,y+j*r,color=c,width=3)
            dot(x+i*r,y+j*r,r*.55,c)
            dot(x+i*r,y+j*r,r*.26,WHITE)
    dot(x,y,r*.75,c)
    dot(x,y,r*.3,WHITE)


def ring(key,layout,t,x,y,r,highlight=True):
    data=CLIPS[key][t]
    slot=np.arange(24)*2
    angle=(slot+data[5:29])/R-math.pi/2
    loc=np.stack([x+r*np.cos(angle),y+r*np.sin(angle)],-1)
    distance=np.linalg.norm(loc[:,None]-loc[None,:],axis=-1)*R/r
    np.fill_diagonal(distance,100.)
    i,j=np.unravel_index(distance.argmin(),distance.shape)
    assert abs(distance[i,j]-data[0])<.00001
    a=OPS["strong"][layout,(t//2)%24]
    for k in range(24):
        line(*loc[k],*loc[(k+1)%24],color=PLUM if a[k] else "#b6c8da",width=6 if a[k] else 3)
    for k,(xx,yy) in enumerate(loc):
        c=INK
        if highlight and k in (i,j):
            c=RED if data[0]<1 else GREEN
            dot(xx,yy,20,PINK if data[0]<1 else MINT)
        quad(xx,yy,c)
    return data


def links():
    line(92,722,143,722,color=PLUM,width=6)
    text(160,721,"Strong link",26,GRAY,"b")
    line(364,722,418,722,color="#b6c8da")
    text(433,721,"Weak link",26,GRAY,"b")


def intro(step,t):
    header("Can one more check make a swarm less safe?","THE QUESTION","Matched simulation   /   seed 71001")
    ring("2/intact/forward/0000",2,t,420,471,200)
    text(420,450,"24",66,INK,"h","mm")
    text(420,518,"drones",33,GRAY,"b","mm")
    links()
    text(862,289,"ONE CHANGE",27,PLUM,"b")
    text(853,388,"0110",89,BLUE,"c")
    line(1103,388,1255,388,color=INK,width=6)
    line(1234,367,1255,388,1234,409,color=INK,width=6)
    text(1305,388,"0111",89,GREEN,"c")
    text(858,514,"A comparison at the same delay.",38,INK,"b")
    text(858,587,"Only the identity check changes.",36,GRAY)
    text(858,685,"Opening view: intact control, 11.2 s run.",31,GRAY)
    band("Flag a run if any sampled pair is closer than 1.00 m." if step else
         "From a Boolean lattice to a swarm in motion")


def layout_scene(step,t):
    header("The same links move in opposite directions","SPACE AND TIME","No monitor    /    0.2 s delay")
    for j,(layout,name) in enumerate([("forward","With the gust"),("reverse","Against the gust")]):
        x=64+914*j
        rect(x,234,873,459,WHITE,10,RULE)
        ring(f"2/intact/{layout}/0000",j+2,t,x+240,462,174,False)
        text(x+468,344,name,36,INK,"b")
        if step:
            text(x+468,451,f"{RESULTS[layout,'0000']} / 256",52,PLUM,"c")
            text(x+468,527,"runs below 1 m",30,GRAY)
        else:
            text(x+468,440,["Clockwise","Counterclockwise"][j],31,PLUM,"b")
            text(x+468,519,"12 strong links",30,GRAY)
        text(x+468,619,"Tick "+str(t),26,GRAY,"c")
    links()
    text(1835,726,"Ring replay: 71001     /     Counts: all seeds" if step else
         "Seed 71001    /    Links advance every two ticks",26,GRAY,"b","rm")
    band("One moving disturbance. No injected controller fault. Different spacing outcomes." if step else
         "A discrete analogy to Konstantin Lurie's dynamic materials.")


def spectral(step):
    header("A spectrum can miss the wrong address","SPECTRAL HEALTH","24 × 24 control matrix")
    rect(65,232,935,505,WHITE,10,RULE)
    text(105,286,"Singular values by rank",34,INK,"b")
    base=OPS["spectrum"][0,0,0]
    gain=OPS["spectrum"][3,0,0]
    for j,values in enumerate([base,gain] if step else [base]):
        pts=[(130+i*35,649-10*v) for i,v in enumerate(values)]
        line(*[a for pt in pts for a in pt],color=PLUM if j else BLUE,width=4)
        for x,y in pts:
            dot(x,y,5,PLUM if j else BLUE)
    for i in [0,5,11,17,23]:
        text(130+i*35,688,str(i+1),24,GRAY,"c","mm")
    for v in (0,10,20,30):
        text(110,649-10*v,str(v),20,GRAY,"c","rm")
    text(1071,282,"What the monitor sees",36,INK,"b")
    for i,(name,v,c) in enumerate([("Intact","1.00",BLUE),("Local gain","1.69",PLUM),
                                    ("Shift by one","1.00",BLUE)]):
        if i and not step: continue
        y=383+83*i
        text(1071,y,name,34,INK,"b")
        text(1800,y,v+" ×",43,c,"c","rm")
    text(1071,643,"Alarm above 1.25 × nominal peak",31,GRAY,"b")
    text(1071,699,"Fixed block   /   phase 0",27,GRAY)
    band(["Inspired by Charles H. Martin. This is a feedback matrix, not neural weights.",
          "A column permutation preserves every singular value.",
          "Determinant sign:   intact  +1     /     shift one  -1     /     shift two  +1"][step])


def hasse(step):
    header("One edge adds one monitor","HASSE DIAGRAM","16 sets    /    32 edges")
    loc={}
    for count in range(5):
        ids=[i for i in range(16) if i.bit_count()==count]
        for j,i in enumerate(ids):
            loc[i]=(581+(j-(len(ids)-1)/2)*180,700-105*count)
    for i in loc:
        for b in (1,2,4,8):
            if not i&b:
                line(*loc[i],*loc[i+b],color="#b4c6d4",width=3)
    if step>1:
        line(*loc[6],*loc[7],color=PLUM,width=9)
    for i,(x,y) in loc.items():
        fg,bg=INK,WHITE
        if i==6 and step>=1: fg,bg=WHITE,BLUE
        if i==7 and step==2: fg,bg=WHITE,GREEN
        rect(x-61,y-28,122,56,bg,8,RULE)
        text(x,y,f"{i:04b}",32,fg,"c","mm")
    text(1209,275,"Read the four bits left to right",33,INK,"b")
    for j,(letter,msg) in enumerate(zip("SCQI",["Spectrum","Current forecast","Queued forecast","Input identity"])):
        y=368+86*j
        lit=(j in (1,2) and step>=1) or (j==3 and step==2)
        dot(1236,y,28,(GREEN if j==3 else BLUE) if lit else GRAY)
        text(1236,y,letter,29,WHITE,"c","mm")
        text(1290,y,msg,32,INK,"b")
    band(["Set inclusion orders the monitors. It does not order the risks.",
          "0110    /    Compare the next command at the current and predicted states.",
          "0110 to 0111    /    The last bit checks the input belongs to the right drone."][step])

def paired(seed,t):
    header("The same extra check can help or hurt","PAIRED REPLAY",f"Selected seed {seed}    /    tick {t}")
    for j,arm in enumerate(("0110","0111")):
        x=63+j*913
        key=f"4/{seed}/{arm}"
        rect(x,223,879,519,WHITE,10,RULE)
        text(x+35,275,arm,42,GREEN if j else BLUE,"c")
        text(x+191,274,["Two forecasts","Add identity check"][j],34,INK,"b")
        f=ring(key,1,t,x+243,516,178)
        gap=f[0]
        # Magnify the actual pair distance along its chord, relative to 1 m.
        c=GREEN if gap>=1 else RED
        text(x+243,438,"Gap vs. limit",25,INK,"b","mm")
        bar=x+132
        length=222*gap/2
        line(bar,517,bar+222,517,color=RULE,width=4)
        line(bar+111,484,bar+111,551,color=INK,width=3)
        line(bar,517,bar+length,517,color=c,width=6)
        dot(bar,517,7,c)
        dot(bar+length,517,8,c)
        text(x+243,575,"1 m",25,GRAY,"b","mm")
        text(x+467,371,"Closest pair now",29,GRAY,"b")
        text(x+467,455,f"{gap:.3f} m",61,RED if gap<1 else GREEN,"c")
        label(x+467,547,["PRIMARY SENT","BACKUP SENT"][int(f[3])],ORANGE if f[3] else BLUE,
              GOLD if f[3] else ICE)
        text(x+467,636,"Four ticks in transit",29,GRAY)
        for p in range(4):
            active=CLIPS[key][t-3+p,3]
            rect(x+467+p*78,680,67,14,ORANGE if active else BLUE,4)
    band("Alternating links    /    Input shift at tick 22    /    Double forcing    /    Limit 1.00 m")


def counts(step):
    header("Does the direction hold up?","ONE COVER RELATION","Shifted inputs    /    double forcing")
    for n,(name,x) in enumerate(zip(["Delay","0110","0111","Helped","Hurt","Unchanged"],
                                   [170,485,749,1060,1375,1677])):
        text(x,290,name,32,GRAY,"b","mm")
    for j,lag in enumerate([4,8]):
        if j and not step: continue
        y=416+j*173
        r=COUNTS[lag]
        rect(63,y-73,1792,146,WHITE,9,RULE)
        values=[str(lag)+" ticks",r["before"],r["after"],r["rescued"],r["harmed"],
                str(256-int(r["rescued"])-int(r["harmed"]))]
        for v,x,c in zip(values,[170,485,749,1060,1375,1677],[INK,BLUE,GREEN,INK,RED,INK]):
            text(x,y,v,43,c,"c","mm")
    text(957,716,"First two counts: runs with a spacing violation, out of 256.  Last three: paired outcomes.",
         30,GRAY,"b","mm")
    band("A difference of one run does not establish a general reversal." if step else
         "A fall of 16 in the total hides one newly failing case.")


def smooth(step,n):
    header("Change one trial instead of one monitor","SMOOTH SENSITIVITY","256 binary outcomes    /    replace one")
    rect(65,227,1058,517,WHITE,10,RULE)
    raw=step==0
    text(104,281,"Absolute change in the raw rate" if raw else "Change in negative log score",34,INK,"b")
    def y(v):
        return 653-v*300/.008 if raw else 653-v*350/.8
    def x(k):
        return 184+k*27
    for tick in ([0,.002,.004,.006] if raw else [0,.2,.4,.6]):
        yy=y(tick)
        line(184,yy,1054,yy,color=RULE,width=2)
        text(161,yy,f"{tick:.3f}" if raw else f"{tick:.1f}",24,GRAY,"c","rm")
    for k in range(0,33,4):
        text(x(k),685,str(k),24,GRAY,"c","mm")
    text(614,721,"Number of failed trials (first 32 shown)",23,GRAY,"b","mm")
    for key,c in [("local",BLUE),("smooth",PLUM)]:
        if key=="smooth" and step<2: continue
        pts=[(x(i),y(1/256 if raw else float(CURVE[i][key]))) for i in range(33)]
        line(*[a for pt in pts for a in pt],color=c,width=5)
        dot(*pts[n],9,c)
    line(x(n),320,x(n),650,color=INK,width=2)
    text(1202,291,"One record, not one drone",35,INK,"b")
    text(1203,378,"k  =  "+str(n)+" failures",37,INK,"c")
    if raw:
        text(1202,465,"Rate = k / 256",32,INK,"c")
        text(1202,555,"1 / 256 = 0.00390625",36,BLUE,"c")
    else:
        text(1202,457,"-ln( (k + 1) / 258 )",33,INK,"c")
        text(1202,549,f"Local      {float(CURVE[n]['local']):.3f}",38,BLUE,"c")
        if step>=2:
            text(1202,619,f"Smooth     {float(CURVE[n]['smooth']):.3f}",38,PLUM,"c")
            text(1202,694,"Distance discount: beta = 0.10",27,GRAY,"b")
    band(["Two datasets are neighbors if they differ in one trial. The policy stays fixed.",
          "Add one to both outcome counts. Local sensitivity is the larger one-step change.",
          "Purple: maximum local change after discounting over all 257 possible counts.",
          "Five changes from 6 to 1:   exp(-0.10 × 5) × ln(2) = 0.420.   Not an error bar."][step])


FRONT=[r for r in rows("frontier.csv") if r["fee"]=="1.0"]


def frontier(step,t):
    header("One risk, two possible scores","RISK AND REWARD","Main sweep    /    equal condition weights")
    rect(67,221,1015,532,WHITE,9,RULE)
    text(109,266,"Net score",28,INK,"b")
    def x(r): return 202+1130*r
    def y(s): return 670-1330*(s-.42)
    for tick in (.45,.50,.55,.60,.65):
        line(188,y(tick),1040,y(tick),color=RULE,width=2)
        text(164,y(tick),f"{tick:.2f}",25,GRAY,"c","rm")
    for tick in (0,.2,.4,.6):
        text(x(tick),680,f"{tick:.0%}",25,GRAY,"c","mm")
    text(612,725,"Fraction of runs below 1 m",25,INK,"b","mm")
    for side in ("upper","lower"):
        prev=None
        for r in FRONT:
            if r["side"]!=side: continue
            p=(x(float(r["risk"])),y(float(r["score"])))
            c=PLUM if side=="lower" else GREEN if r["efficient"]=="1" else GRAY
            if prev: line(*prev,*p,color=c,width=6)
            prev=p
    if step:
        line(x(t/100),319,x(t/100),666,color=INK,width=3)
        for r in FRONT:
            if abs(float(r["risk"])-t/100)<.0007:
                dot(x(t/100),y(float(r["score"])),8,INK)
    text(1178,284,"Primary share minus penalty",36,INK,"b")
    text(1178,365,"Penalty: drone time more than",30,GRAY)
    text(1178,413,"0.45 m from the assigned slot.",30,GRAY)
    text(1178,517,"Best at 20%     0.633",40,GREEN,"c")
    text(1178,597,"Worst at 20%    0.478",40,PLUM,"c")
    text(1178,700,"Gray: dominated upper boundary",28,GRAY,"b")
    band("Illustrative scoring rule. A risk level on this chart is not a permission to fly.")


def end(step):
    header("Two kinds of neighbors","TAKEAWAY","Illustrative ring model    /    11.2 seconds")
    for j,(top,big,detail,c) in enumerate([
            ("Controller space","0110   to   0111","One extra check",BLUE),
            ("Data space","6   to   5 or 7","One changed trial",PLUM)]):
        x=66+914*j
        rect(x,268,873,383,WHITE,10,RULE)
        text(x+42,340,top,39,c,"b")
        text(x+42,456,big,59,INK,"c")
        text(x+42,569,detail,33,GRAY,"b")
    band("Compare matched cases. Report the new failures as well as the rescues." if step else
         "Smooth sensitivity alone does not provide differential privacy or flight certification.")


@lru_cache(maxsize=6)
def draw(i,t):
    m,step,words=CUES[i]
    image=art.canvas()
    if m=="intro": intro(step,t)
    if m=="layout": layout_scene(step,t)
    if m=="spec": spectral(step)
    if m=="graph": hasse(step)
    if m in ("good","bad"): paired(71016 if m=="good" else 71095,t)
    if m=="counts": counts(step)
    if m=="smooth": smooth(step,t)
    if m=="front": frontier(step,t)
    if m=="end": end(step)
    art.footer(words)
    return image


def frame(i,frac,progress):
    m,step,_=CUES[i]
    lo,hi=0,0
    if m=="intro": lo,hi=(step*12,step*12+12)
    elif m=="layout": lo,hi=(25+step*16,41+step*16)
    elif m=="good": lo,hi=({22:16,26:22,30:26}[step],step)
    elif m=="bad": lo,hi=21,30
    elif m=="smooth": lo,hi=[(29,6),(22,6),(29,6),(6,6)][step]
    elif m=="front": lo,hi=[(0,0),(6,20),(20,67)][step]
    t=round(lo+(hi-lo)*art.smooth(frac/(.68 if m in ("good","bad") else .92)))
    image=art.canvas(draw(i,t).copy())
    rect(0,1072,1920*progress,8,art.AQUA)
    return image


def verify():
    assert [COUNTS[4][k] for k in ("before","after","rescued","harmed")]==["22","6","17","1"]
    assert COUNTS[8]["net"]=="1"
    assert float(CURVE[6]["witness_count"])==1
    assert round(float(CURVE[6]["smooth"]),3)==.420
    assert np.allclose(OPS["spectrum"][0],OPS["spectrum"][2])
    for seed,won in ((71016,True),(71095,False)):
        for j,arm in enumerate(("0110","0111")):
            assert (CLIPS[f"4/{seed}/{arm}"][:,0].min()<1)==(won!=bool(j))


if __name__=="__main__":
    media.frame=frame
    media.verify=verify
    media.main()
