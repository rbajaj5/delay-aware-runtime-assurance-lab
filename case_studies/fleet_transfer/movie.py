"""Narrated evidence replay. Uses the lab's shared local voice and video tools."""
from functools import lru_cache
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"coding_agent_claims"/"observability"))
import trajectory_film as media
from trajectory_film import art, text, label, dot, line, rect
from trajectory_film import BLUE, GREEN, INK, GRAY, WHITE, RED, MINT, GOLD, ORANGE, ICE, PINK, RULE, PLUM

CUES = [
 ("open",0,"Can a robotaxi learn when to take a parking spot | from a drone waiting for a landing pad?"),
 ("open",1,"We tested that idea with simulated flights and pickups. | These are not Waymo records."),
 ("fit",0,"We took the time from clearance to finish for a hundred | and twenty eight flights, then put both clocks on the same scale."),
 ("fit",1,"How likely is the bay still busy? The model uses the service wave, | time since admission, and the last time we saw the owner."),
 ("fit",2,"We transferred two learned timing patterns and adapted them | on four pickup schedules. We also trained without drones."),
 ("curb",8,"Watch vehicle twenty four at Market. | Both dispatchers see it take the only bay at tick eight."),
 ("curb",10,"At tick nine the normal reports stop. | On the right, a separate check at tick ten says it's still busy."),
 ("curb",11,"Now the car has left. We can see the empty bay in the replay. | Neither dispatcher gets that information automatically."),
 ("curb",14,"The model on the right picks Market for a fresh check. | It confirms the bay is empty. Vehicle thirty three gets in."),
 ("curb",24,"On the left, the dispatcher waits until reports return. | Same request. Ten extra ticks of waiting."),
 ("means",0,"We tried five hundred and twelve new schedules. | Waiting alone completed about thirty two pickups out of forty eight."),
 ("means",1,"The transferred model with one check per tick finished almost forty. | Neither policy had overlapping vehicles in a bay."),
 ("means",2,"But keep the checks and remove drone training. | The result is almost identical. Even a simple age rule competes."),
 ("blocks",0,"What about groups? With four waiting cars, there are six ways | to group two of them with the current owner."),
 ("blocks",1,"Giving extra weight to those triples increased total waiting. | It did not show a clear gain in pickups."),
 ("weights",0,"We also tried a portfolio approach. Split the weight across bays, | penalize uncertain choices, then draw one bay to check."),
 ("weights",1,"That allocation came close to simply picking the top score. | Only a verified vacancy can clear the reservation here."),
 ("stress",0,"Now let the prediction alone release a bay. | It looks good when every visit ends within six ticks."),
 ("stress",1,"Then we added four ticks to about one visit in ten. | The same rule produced overlaps in three hundred and one schedules."),
 ("stress",2,"Using the prediction to choose a check instead had no overlaps here. | The check is assumed instant and accurate."),
 ("close",0,"In this simulation the useful change was getting fresh evidence. | We found no clear advantage from the drone training itself."),
 ("close",1,"A model can suggest where to look. | The monitor still needs a reason to let the next car in."),
]
media.CUES = art.CUES = CUES
media.CACHE = art.CACHE = ROOT/".film"
media.STEM = ROOT/"pads-to-pickups"
media.MOVIE_TITLE = "From landing pads to pickup bays | Ravi Bajaj | Synthetic GPU experiment"
if __name__ == "__main__" and "--voice" in sys.argv:
    media.main()
    raise SystemExit

import math
from itertools import combinations

RESULT = json.loads((ROOT/"results.json").read_text())
M = RESULT["data"]["new"]["conditions"]["outage"]["means"]
S = json.loads((ROOT/"stress.json").read_text())["results"]
EX = RESULT["data"]["replication"]["example"]
LEARN = json.loads((ROOT/"factors.json").read_text())
SAGE = "#14644e"


def header(title, section):
    rect(0,0,1920,86,INK)
    text(66,41,"RAVI BAJAJ    /    FLEET LAB     +     "+section.upper(),26,art.AQUA,"b")
    text(1854,41,"SYNTHETIC    /    CUDA    /    48 VEHICLES",25,WHITE,"b","rm")
    text(64,155,title,56,INK,"h",width=1770)


def band(msg):
    rect(65,774,1790,85,INK,10)
    text(960,816,msg,33,WHITE,"b","mm",1718)


def car(x,y,i,color):
    rect(x-40,y-65,80,130,color,24)
    rect(x-30,y-44,60,20,INK,8)
    rect(x-30,y+30,60,15,INK,8)
    for dx in (-21,21):
        rect(x+dx-8,y-56,16,7,WHITE,2)
    text(x,y+1,f"{i:02}",33,WHITE,"c","mm")


def drone(x,y,i):
    for dx in (-39,39):
        for dy in (-39,39):
            line(x,y,x+dx,y+dy,color=INK,width=11)
            dot(x+dx,y+dy,25,PLUM)
            dot(x+dx,y+dy,16,WHITE)
            line(x+dx-13,y+dy+5,x+dx+13,y+dy-5,color=PLUM,width=4)
    dot(x,y,30,INK)
    text(x,y,str(i),25,WHITE,"c","mm")


def opening(step):
    header("Can landing pads teach us how to share a curb?", "Transfer learning")
    for j in (0,1):
        x = 65+j*910
        c = GREEN if j else PLUM
        rect(x,245,879,467,WHITE,12,RULE)
        text(x+35,310,["01    Drone missions","02    Robotaxi pickups"][j],41,c,"b")
        for z in range(4):
            xx=x+123+z*210
            rect(xx-84,380,168,190,MINT if j else ICE,10)
            if j:
                car(xx,473,[24,1,48,44][z],GREEN)
            else:
                drone(xx,473,z+1)
        text(x+36,640,["16 aircraft     /     4 pads     /     8 schedules",
                        "48 requests    /    4 bays    /    48 ticks"][j],31,INK,"b",width=810)
    band("Flight logs and pickup schedules are simulated. No private fleet data." if step else
         "One resource, many requests.  When is it free again?")


def fit_scene(step):
    header("Transfer the timing, not the vehicles", "Training data")
    rect(65,235,850,485,WHITE,12,RULE)
    text(103,291,"Service time after rescaling",36,INK,"b")
    cars = [j[2] for j in EX["jobs"]]
    for k, values in enumerate([[r[-1]/LEARN["scale_s_per_tick"] for r in LEARN["source_rows"]],cars]):
        y=400+164*k
        col = (PLUM,GREEN)[k]
        text(102,y-40,["Flights (128)","Cars (seed 23001)"][k],27,col,"b")
        line(130,y+46,840,y+46,color=RULE)
        count={}
        for v in values:
            bin_id=round(v*100)
            n=count.get(bin_id,0)
            count[bin_id]=n+1
            dot(145+150*(v-2),y+33-4*n,3,col)
    for tick in range(2,7):
        text(145+150*(tick-2),653,str(tick),28,GRAY,"c","mm")
    text(808,653,"ticks",25,GRAY)
    rect(942,235,912,485,WHITE,12,RULE)
    text(980,291,"What does each entry predict?",36,INK,"b")
    text(980,359,"Chance of still being busy",35,BLUE,"b")
    for i,s in enumerate(["Service wave in the queue","Last confirmed busy time","Elapsed time since the grant"]):
        yy=438+75*i
        dot(1007,yy,22,BLUE if step else GRAY)
        text(1007,yy,str(i+1),25,WHITE,"c","mm")
        text(1050,yy,s,32,INK)
    text(982,664,"Rank 3    /    400 of 516 supported cells used",29,GRAY,"b")
    band(["Mean flight duration: 19.31 seconds. We map the mean to four service ticks.",
          "Missing reports are unknown. The model estimates a probability, not a clearance.",
          "Four training schedules. Another 512 schedules for evaluation."][step])


def curb(t):
    header("When does vehicle 33 get the Market bay?", "One replay   /   seed 23001")
    label(1555,150,f"TICK    {t:02d}   /   48",BLUE,ICE,300)
    for j,key in enumerate(["queue","check_transfer"]):
        x=65+910*j
        run=EX["replay"][key]
        ev=run["events"][t]
        start=run["start"]
        present=[i for i,(z,_,d) in enumerate(EX["jobs"]) if z==0 and 0<=start[i]<=t<start[i]+d]
        wait=sorted((a,i) for i,(z,a,d) in enumerate(EX["jobs"]) if z==0 and a<=t and (start[i]<0 or start[i]>t))
        rect(x,231,878,510,WHITE,12,RULE)
        text(x+32,289,["Wait for reports","Predict where to check"][j],38,INK,"b")
        c = GREEN if j else BLUE
        hit=any(EX["jobs"][i][0]==0 for i in ev["probe"])
        state = ("CHECK: CLEAR" if ev["clear"] else "CHECK: BUSY") if hit else (
            "NO REPORT" if 9<=t<24 else "REPORT ON")
        label(x+560,289,state,ORANGE if state=="NO REPORT" else GREEN,
              GOLD if state=="NO REPORT" else MINT,285)
        rect(x+34,361,200,193,ICE if not j else MINT,10,c)
        if present:
            car(x+134,457,present[0]+1,c)
        else:
            text(x+134,453,"Empty",32,GRAY,"b","mm")
        text(x+277,374,"Reservation",27,GRAY,"b")
        owner=[i for i in ev["held"] if EX["jobs"][i][0]==0]
        text(x+277,432,"Vehicle "+str(owner[0]+1) if owner else "Open",37,c,"b")
        msg = "33 waiting" if start[32]>t else f"33 admitted at tick {start[32]}"
        text(x+277,511,msg,34,INK,"b")
        text(x+34,598,f"Queue   /   {len(wait)} waiting",27,GRAY,"b")
        for n,(_,i) in enumerate(wait):
            xx=x+35+n*72
            rect(xx,646,60,54,c if i==32 else "#e9eff5",6)
            text(xx+30,672,str(i+1),26,WHITE if i==32 else INK,"c","mm")
    band("Bay icons show simulator truth after dispatch. Checks happen before dispatch." if t<24
         else "Vehicle 33 entered at tick 14 instead of 24. That is one replay, not the mean.")


def compare(step):
    header("What actually increased throughput?", "512 new schedules   /   outage")
    names=["Wait for reports","Transfer + check","Cars only + check","Known dwell law + check"]
    text(67,255,"Policy",28,GRAY,"b")
    text(661,255,"Mean completed by tick 48",28,GRAY,"b")
    text(1823,255,"Overlaps",28,GRAY,"b","rm")
    for n,k in enumerate(["queue","check_transfer","check_target","check_age"]):
        y=340+108*n
        if n>[0,1,3][step]:
            continue
        col=[GRAY,GREEN,BLUE,PLUM][n]
        rect(65,y-46,1790,92,WHITE,9,RULE)
        v=M[k]["completed"]
        text(94,y,names[n],34,INK,"b")
        rect(659,y-17,780,34,"#e9eff5",5)
        rect(659,y-17,780*v/48,34,col,5)
        text(1584,y,f"{v:.2f}",42,col,"c","rm")
        text(1776,y,str(M[k]["episodes_with_overlap"]),41,INK,"c","mm")
    band(["Routine reports missing from tick 9 through tick 23.",
          "The extra channel answers one independent check per tick.",
          "Transfer minus cars only:  -0.002 pickups    /    paired 95% interval:  -0.047 to +0.041"][step])

def blocks(step,n):
    header("Does counting triples help?", "Group priority")
    rect(65,232,861,506,WHITE,12,RULE)
    text(104,285,"Example: four requests waiting",34,INK,"b")
    pair=list(combinations(range(4),2))[n]
    for i in range(4):
        x=178+i*205
        line(494,420,x,590,color=PLUM if i in pair else RULE,width=7)
        car(x,610,i+1,PLUM if i in pair else GRAY)
    car(494,419,5,GREEN)
    text(597,412,"Owner",30,GREEN,"b")
    rect(950,232,905,506,WHITE,12,RULE)
    text(1006,300,"1 owner + 2 waiting agents",36,INK,"b")
    text(1006,379,"4 × 3 / 2 = 6 triples",46,PLUM,"b")
    if step:
        for j,(key,name) in enumerate([("linear","Count waiting"),("triples","Add triples")]):
            y=534+j*94
            text(1007,y,name,31,INK,"b")
            text(1518,y,f"{M[key]['completed']:.2f}",39,GREEN,"c","rm")
            text(1795,y,f"{M[key]['wait_ticks']:.1f}",39,INK,"c","rm")
        text(1518,462,"Finished",27,GRAY,"b","rm")
        text(1795,462,"Wait ticks",27,GRAY,"b","rm")
    else:
        text(1006,520,"Weight the chance of a free bay",32,GRAY)
        text(1006,576,"by how many requests it affects.",32,GRAY)
    band("Mean total wait rose by 16.08 ticks per schedule." if step else
         "One block per bay. These triples are derived from the queue length.")


def weight_example():
    run=EX["replay"]["portfolio"]
    u=[0.]*4
    w,l,a=LEARN["factors"]["transfer"]
    for i in run["events"][10]["held"]:
        z,arrival,_=EX["jobs"][i]
        rank=sum((v,j)<(arrival,i) and zone==z for j,(zone,v,_) in enumerate(EX["jobs"]))
        start=run["start"][i]
        last=max([start]+[t for t in range(start+1,11) if i in run["events"][t]["probe"]])
        logit=sum(x*y*k for x,y,k in zip(w[min(3,rank)],l[last-start],a[11-start]))
        u[z]=1/(1+math.exp(logit))
    lo,hi=-2.,1.
    for _ in range(50):
        mid=(lo+hi)/2
        weights=[max(0,(x-mid)/(x*(1-x)+.05)) for x in u]
        if sum(weights)>1: lo=mid
        else: hi=mid
    return weights


def weights(step):
    header("One check to spend. Which bay gets it?", "Portfolio allocation")
    for i,(a,b,c) in enumerate([("01","Forecast","Chance the bay is free"),
                               ("02","Allocate","Balance gain and variance"),
                               ("03","Verify","Check one bay before entry")]):
        x=65+i*605
        rect(x,272,576,271,WHITE,10,RULE)
        text(x+33,332,a,34,[BLUE,PLUM,GREEN][i],"c")
        text(x+33,407,b,47,INK,"b")
        text(x+33,488,c,32,GRAY,"r",width=510)
    if step:
        text(960,651,f"Weighted draw    {M['portfolio']['completed']:.3f}          Highest score    {M['check_transfer']['completed']:.3f}",
             46,INK,"b","mm")
    else:
        for i,(name,v) in enumerate(zip(["Market","Mission","Howard","Folsom"],weight_example())):
            x=75+i*451
            text(x,626,name,30,INK,"b")
            text(x+366,626,f"{v:.1%}",30,PLUM,"c","rm")
            rect(x,677,368,20,RULE,5)
            if v>.01: rect(x,677,v*368,20,PLUM,5)
    band("Both methods check one bay at a time. Figures are mean completed pickups." if step else
         "Seed 23001, tick 11: the dispatcher samples Mission and confirms a vacancy.")


def stress(step):
    header("What if a pickup runs late?", "Follow-up stress test")
    text(74,280,"Admission rule",32,GRAY,"b")
    text(1130,280,"Normal stays",32,GRAY,"b","rm")
    text(1732,280,"With overruns",32,GRAY,"b","rm")
    for i,(name,key) in enumerate([("Six-tick timer","bound"),("Prediction releases bay","release_transfer"),
                                   ("Verified check","check_transfer")]):
        if i==2 and step<2:
            continue
        y=389+129*i
        rect(65,y-53,1790,106,WHITE,10,RULE)
        text(99,y,name,37,INK,"b")
        text(1130,y,f"{M[key]['episodes_with_overlap']} / 512",44,GREEN,"c","rm")
        if step:
            v=S[key]["episodes_with_overlap"]
            text(1732,y,f"{v} / 512",44,RED if v else GREEN,"c","rm")
    band("Schedules with any overlap   /   No physical collisions modeled" if step!=1 else
         "Added four ticks to 2,544 of 24,576 visits. No retraining.")


def close():
    header("Predict where to look. Verify before release.", "What transferred?")
    rect(65,255,1790,450,INK,10)
    for i,(top,bottom,col) in enumerate([("+7.82","Checks vs. waiting",art.AQUA),
                                          ("-0.002","Transfer vs. cars only",art.SKY),
                                          ("0 / 512","Checked overlaps*",art.AQUA)]):
        x=377+574*i
        text(x,409,top,84,col,"c","mm")
        text(x,531,bottom,35,WHITE,"b","mm")
    text(960,629,"First two: mean pickup differences.   *Schedules with overlap in the overrun test.",
         29,WHITE,"r","mm")
    band("Assumes an accurate, immediate check. No road validation or deadline guarantee.")


@lru_cache(maxsize=8)
def still(i,t,n):
    mode, step, words = CUES[i]
    img = art.canvas()
    if mode=="open": opening(step)
    elif mode=="fit": fit_scene(step)
    elif mode=="curb": curb(t)
    elif mode=="means": compare(step)
    elif mode=="blocks": blocks(step,n)
    elif mode=="weights": weights(step)
    elif mode=="stress": stress(step)
    else: close()
    art.footer(words)
    return img


def frame(i,frac,progress):
    mode,t,_=CUES[i]
    if mode=="curb" and CUES[i-1][0]==mode:
        old=CUES[i-1][1]
        t=round(old+(t-old)*art.smooth(frac/.62))
    n=min(5,int(6*frac)) if mode=="blocks" else 0
    img=art.canvas(still(i,t,n).copy())
    rect(0,1072,1920*progress,8,art.AQUA)
    return img


def verify():
    r=EX["replay"]
    assert r["queue"]["start"][32]==24 and r["check_transfer"]["start"][32]==14
    assert 23 in r["check_transfer"]["events"][10]["probe"]
    assert 23 in r["check_transfer"]["events"][14]["clear"]
    assert S["release_transfer"]["episodes_with_overlap"]==301
    assert S["check_transfer"]["episodes_with_overlap"]==0
    assert LEARN["target_observed"]==400
    assert round(M["check_transfer"]["completed"]-M["queue"]["completed"],2)==7.82
    for t in range(8,25):
        art.canvas()
        curb(t)


if __name__=="__main__":
    media.frame=frame
    media.verify=verify
    media.main()
