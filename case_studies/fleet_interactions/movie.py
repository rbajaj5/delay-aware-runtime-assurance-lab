"""Render the two ATIF sessions. No live or proprietary fleet data."""
import json
from pathlib import Path
import sys
from functools import lru_cache
from statistics import mean

from trajectory import read

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"coding_agent_claims"/"observability"))
import trajectory_film as media
from trajectory_film import art, text, label, dot, line, rect, title
from trajectory_film import BLUE, GREEN, INK, GRAY, WHITE, RED, MINT, GOLD, ORANGE, ICE, PINK, RULE, PLUM

CUES=[
 ("open",0,"What do forty eight independent personal agents have in common? | They all want a ride, and there are only four pickup bays."),
 ("open",1,"This is a synthetic San Francisco example. | No live tracking or private dispatch data is involved."),
 ("matrix",8,"One row per vehicle. One column per pickup zone. | A colored mark means the request is waiting or being served."),
 ("matrix",10,"Stack these rectangles over time, and we have a tensor. | A group can be as large as the number of active requests in a column."),
 ("math",0,"Which vehicles use the same zone at the same time? | Multiplying the matrix by its transpose gives us the pairs."),
 ("math",1,"But three pairs can meet at different times. | Did all three vehicles ever share a group at once?"),
 ("math",2,"A third order tensor counts those joint appearances. | It keeps a distinction that the pair totals can lose."),
 ("both",8,"Let's follow the Market pickup. Vehicle twenty four holds the bay. | Both policies have exactly the same information."),
 ("both",9,"At tick nine, every occupancy report goes missing. | A missing report is not a report of an empty bay."),
 ("both",10,"On the left, missing means zero. Three vehicles now share one bay. | On the right, the queue remembers the first reservation."),
 ("both",14,"Now the bay really is empty on the right. | But without confirmation, nobody else gets in."),
 ("both",18,"Each waiting agent acts independently. | They form a group because they need the same resource."),
 ("both",24,"At tick twenty four, reports return. | The next vehicle can finally use the reserved bay."),
 ("atif",0,"Look at the same request in both agent traces. | Vehicle thirty three gets the bay at tick nine, or at tick twenty four."),
 ("atif",1,"We added separate simulator records for true occupancy. | The controller cannot see those hidden labels."),
 ("results",0,"In this replay, the left side finished all forty eight pickups, | but logged forty six instances of overlapping bay use."),
 ("results",1,"The queue finished thirty one, with no overlaps. | Its biggest group had ten vehicles. Most were waiting."),
 ("batch",0,"We ran a hundred and twenty eight matched schedules per condition. | With complete reports, the policies agreed."),
 ("batch",1,"When reports went missing, the queue avoided overlaps here, | but completed fewer pickups by the deadline."),
 ("end",0,"A busy group is not necessarily an unsafe one. | Track who is waiting, who is admitted, and what is still unknown.")
]
media.CUES=CUES
art.CUES=CUES
media.CACHE=art.CACHE=ROOT/".film"
media.STEM=ROOT/"fleet-tensors"
media.MOVIE_TITLE="48 vehicles, four pickup bays | Synthetic ATIF v2.0 replay"
DATA=json.loads((ROOT/"batch.json").read_text())
RUN=[read(ROOT/"traces"/f"{arm}.atif.jsonl") for arm in ("zero","queue")]
COLORS=[BLUE,PLUM,GREEN,ORANGE]
ZONES=DATA["settings"]["zones"]


if __name__=="__main__" and "--voice" in sys.argv:
    media.main()
    raise SystemExit


def car(x,y,col,num):
    rect(x-31,y-48,62,96,col,18)
    rect(x-24,y-30,48,19,INK,6)
    rect(x-24,y+21,48,12,INK,4)
    text(x,y+4,f"{num:02}",23,WHITE,"c","mm")
    for dx in [-18,18]:
        rect(x+dx-6,y-41,12,6,WHITE,2)


def band(msg):
    rect(63,751,1793,98,INK,10)
    text(960,799,msg,35,WHITE,"b","mm",1700)


def opening(step):
    title("48 vehicles. Four pickup bays.","FLEET OBSERVABILITY")
    text(69,244,"Independent clients   /   One vehicle per request   /   No peer messages",34,GRAY)
    for z,name in enumerate(ZONES):
        x=71+449*z
        rect(x,313,424,372,WHITE,12,RULE)
        text(x+26,367,name,39,COLORS[z],"b")
        line(x+26,413,x+391,413,color=RULE)
        group=[i for i,j in RUN[0][2].items() if j[0]==z]
        for n,i in enumerate(group):
            col,row=n%6,n//6
            xx=x+49+col*65
            yy=467+row*74
            rect(xx-25,yy-30,50,61,COLORS[z],13)
            rect(xx-19,yy-21,38,9,INK,4)
            text(xx,yy+6,str(i+1),23,WHITE,"c","mm")
        text(x+390,365,str(len(group)),33,GRAY,"b","rm")
    band("San Francisco street names are illustrative. No Waymo fleet data." if step else
         "What should the dispatcher do when location reports disappear?")


def matrix(t):
    title("A rectangle at each tick","VEHICLE  ×  ZONE  ×  TIME",("Tick "+str(t),BLUE,ICE))
    f=RUN[1][0][t]
    for col in range(3):
        x=68+428*col
        rect(x,228,403,617,WHITE,12,RULE)
        for z in range(4):
            text(x+132+73*z,268,ZONES[z][:3],25,COLORS[z],"b","mm")
        for j in range(16):
            i=16*col+j
            y=316+j*33
            text(x+47,y,f"V{i+1:02}",22,GRAY,"c","mm")
            for z,val in enumerate(f["X"][i]):
                rect(x+101+73*z,y-13,63,26,COLORS[z] if val else "#edf2f6",3)
                if val:
                    text(x+132+73*z,y-1,"1",21,WHITE,"c","mm")
    text(1402,272,"Group sizes",38,INK,"b")
    for z,g in enumerate(f["groups"]):
        y=358+88*z
        text(1404,y,ZONES[z],31,COLORS[z],"b")
        text(1806,y,str(len(g)),37,INK,"c","rm")
        rect(1405,y+31,len(g)*29,11,COLORS[z],4)
    text(1404,737,"48 × 4 × 48",39,INK,"c")
    text(1404,797,"Includes waiting requests",27,GRAY)


def groups(step):
    title("Same pair totals. Different groups.","SMALL MATHEMATICAL EXAMPLE")
    text(68,245,"One zone, three vehicles, four ticks. Count co-presence, not messages.",32,GRAY)
    for j,windows in enumerate([("AB","AC","BC",""),("ABC","A","B","C")]):
        x=67+j*910
        rect(x,312,879,389,WHITE,14,RULE)
        for k,w in enumerate(windows):
            xx=x+120+k*211
            text(xx,367,"Tick "+str(k+1),26,GRAY,"b","mm")
            for n,key in enumerate("ABC"):
                dot(xx-56+n*56,447,25,COLORS[n] if key in w else "#e6ecf2")
                if key in w:
                    text(xx-56+n*56,446,key,23,WHITE,"b","mm")
        line(x+30,505,x+848,505,width=2)
        text(x+440,560,"AB: 1       AC: 1       BC: 1",34,INK,"c","mm")
        text(x+440,635,("ABC together: "+str(sum(w=="ABC" for w in windows))) if step else
             "Pair totals match",34,GREEN if j else BLUE,"b","mm")
    band(["Pairs: sum X(t) times its transpose over the four ticks",
          "Each pair meets once. Only the right side has a three-way meeting.",
          "T(i,j,k) = sum over zones and ticks of X(i,z,t) X(j,z,t) X(k,z,t)"][step])


def both(t):
    title("Who can use the Market bay?","MATCHED OUTAGE    /    SEED 23001",("Tick "+str(t),BLUE,ICE))
    for j,(frames,_,jobs) in enumerate(RUN):
        f=frames[t]
        x=65+911*j
        ids=f["busy"][0]
        waiting=sorted(set(f["groups"][0])-set(ids),key=lambda i:(jobs[i][1],i))
        rect(x,224,874,590,WHITE,15,RULE)
        text(x+34,280,["Missing treated as empty","Queue retains ownership"][j],40,INK,"b")
        unobserved=None in f["observed_before"]
        label(x+34,358,"REPORT MISSING" if unobserved else "REPORT RECEIVED",
              ORANGE if unobserved else GREEN,GOLD if unobserved else MINT)
        text(x+836,358,"Capacity: 1",30,GRAY,"b","rm")
        c=RED if len(ids)>1 else GREEN if ids else GRAY
        rect(x+35,413,803,155,PINK if len(ids)>1 else MINT if ids else "#e7eff4",12)
        for n,i in enumerate(ids):
            car(x+100+94*n,491,c,i+1)
        text(x+804,470,str(len(ids))+" in bay",37,c,"b","rm")
        text(x+804,520,"Overlap" if len(ids)>1 else "In service" if ids else "Vacant",28,c,"b","rm")
        text(x+35,627,"Waiting for Market",30,GRAY,"b")
        text(x+838,627,str(len(waiting)),31,INK,"c","rm")
        for n,i in enumerate(waiting):
            rect(x+37+n*76,683,62,54,ICE,7)
            text(x+68+n*76,710,f"{i+1:02}",26,BLUE,"c","mm")
        if not waiting:
            text(x+36,711,"Queue empty",28,GRAY)
    text(960,857,"Simulator truth after dispatch   /   Report labels refer to observations before dispatch",
         27,GRAY,"b","mm")


def trace(step):
    title("One request, two grant times","ATIF v2.0    /    VEHICLE 33")
    for j,(frames,_,jobs) in enumerate(RUN):
        x=66+910*j
        z,a,s=jobs[32]
        rect(x,271,876,399,WHITE,15,RULE)
        text(x+36,330,["Zero fill","Queue-aware"][j],40,BLUE if not j else GREEN,"b")
        text(x+36,407,"request_pickup   /   "+ZONES[z],34,INK,"c")
        text(x+36,475,f"Requested at {a}    Granted at {s}",32,GRAY,"c")
        line(x+36,521,x+829,521,width=2)
        text(x+36,600,"In bay: "+", ".join(str(i+1) for i in frames[s]["busy"][z]),
             39,RED if not j else GREEN,"b")
    band("The simulator adds occupancy labels. The controller sees only reports." if step else
         "An accepted tool call does not establish exclusive use.")


def comparison(mode,step):
    single=mode=="results"
    title("How much service did waiting cost?" if single else "What changed across 128 schedules?",
          "ONE REPLAY    /    SEED 23001" if single else "MATCHED MEANS    /    48 TICKS")
    data=DATA["results"]
    if single:
        heads=["Finished","Overlap ticks","Largest group"]
        labels=["Zero fill","Queue-aware"]
        keys=("completed","conflict_ticks","peak_group")
        rows=[[str(r[1][key]) for key in keys] for r in RUN]
    else:
        heads=["Overlaps","Overlaps","Finished","Finished"]
        labels=["Full reports","20% missing","15-tick outage"]
        rows=[[f"{mean(data[m][arm][k]):.1f}" for k in ("conflict_ticks","completed")
               for arm in ("zero","queue")] for m in ("clean","drop","outage")]
    for n,h in enumerate(heads):
        x=714+n*(421 if single else 309)
        text(x,290,h,32,INK,"b","mm")
        if not single:
            text(x,346,"Zero fill" if n%2==0 else "Queue-aware",27,BLUE if n%2==0 else GREEN,"b","mm")
    for j,name in enumerate(labels):
        y=427+j*(176 if single else 118)
        rect(65,y-46,1789,101,WHITE,9,RULE)
        text(100,y,name,37,INK,"b")
        for n,val in enumerate(rows[j]):
            x=714+n*(421 if single else 309)
            text(x,y,val,47,INK if single else BLUE if n%2==0 else GREEN,"c","mm")
    band("One overlap = one zone over capacity for one tick. Not a crash." if not single or not step
         else "Groups include waiting vehicles. Waiting is not overlapping.")


@lru_cache(maxsize=4)
def base(idx,tick):
    img=art.canvas()
    mode,step,words=CUES[idx]
    if mode=="open": opening(step)
    elif mode=="matrix": matrix(tick)
    elif mode=="math": groups(step)
    elif mode=="both": both(tick)
    elif mode=="atif": trace(step)
    elif mode in ("batch","results"): comparison(mode,step)
    else:
        opening(1)
        rect(64,746,1791,110,INK,9)
        text(959,797,"Requests tell us who wants the bay. Reports tell us what we know.",36,WHITE,"b","mm")
    art.footer(words)
    return img


def frame(idx,t,p):
    mode,tick,_=CUES[idx]
    prev=CUES[idx-1][1] if idx and CUES[idx-1][0]==mode else 0
    if mode in ("matrix","both"):
        tick=round(prev+(tick-prev)*art.smooth(t/.52))
    img=art.canvas(base(idx,tick).copy())
    rect(0,1072,p*1920,8,art.AQUA)
    return img


def verify():
    for j,arm in enumerate(["zero","queue"]):
        assert RUN[j][2][32][2]==[9,24][j]
        assert RUN[j][1]["completed"]==[48,31][j]
        assert RUN[j][1]["conflict_ticks"]==[46,0][j]
        assert all(DATA["results"]["outage"][arm][k][0]==v for k,v in RUN[j][1].items())
    assert RUN[1][1]["peak_group"]==10
    assert DATA["results"]["clean"]["zero"]==DATA["results"]["clean"]["queue"]


if __name__=="__main__":
    media.frame=frame
    media.verify=verify
    media.main()
