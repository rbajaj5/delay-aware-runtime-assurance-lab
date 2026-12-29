"""Trace figure for case 07. Optional: Pillow and Windows Segoe UI fonts."""
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

from audit import audit

ROOT = Path(__file__).resolve().parent
INK, BLUE, GREEN, RED, GOLD = "#102d41", "#2859b8", "#086b5a", "#a72f3e", "#965309"
SUB, LINE = "#456276", "#cad8e3"


def text(x,y,s,size,color=INK,bold=False,limit=1500):
    face = "segoeuib.ttf" if bold else "segoeui.ttf"
    f = ImageFont.truetype(face, size)
    assert f.getlength(s)<=limit, s
    draw.text((x,y),s,fill=color,font=f,anchor="lm")


def lane(p, x, title, color):
    data = (ROOT / "traces" / f"q07-{p}.atif.jsonl").read_bytes()
    rows = list(map(json.loads,data.splitlines()))
    report, = audit(data)
    ops = {a["action_id"]:a for r in rows if r["type"]=="step" for a in r["step"]["actions"]}
    facts = [r["extension"]["data"] for r in rows if r["type"]=="extension"]
    by_tick = {e["tick"]:e for e in facts}
    text(x,235,title,39,color,True)
    for left,tag in ((0,"WRITE RESPONSE"),(416,"SHARED FILE")):
        text(x+left,306,tag,23,SUB,True)
    for i,t in enumerate((5,6,7)):
        e=by_tick[t]
        agent=e["action_id"].split("-")[2]
        a=ops[e["action_id"]]
        y=391+i*126
        if e["kind"]=="grant":
            text(x,y,"B gets claim 2",32,INK,True)
            text(x,y+41,"A still holds its old copy",25,SUB)
            text(x+416,y,"Empty",31,SUB)
            continue
        accepted=not a["errored"]
        response="Success" if accepted else "Rejected"
        text(x,y,f"{agent}  /  {response}",34,GREEN if accepted else GOLD,True)
        text(x,y+41,f"Claim {a['arguments']['epoch']}  ·  Base r{a['arguments']['base_revision']}",25,SUB)
        text(x+416,y,{"A":"CACHE","B":"RETRY","":"Empty"}["".join(e["stored_lines"])],32,INK,True)
    lost=bool(report["lost"])
    assert (lost and report["two_successes"]) or report["review"]=="A"
    draw.rounded_rectangle((x-12,759,x+599,879),12,"#fee8eb" if lost else "#def3eb")
    text(x+13,793,"A's accepted edit is gone." if lost else "A's patch needs review.",32,
         RED if lost else GREEN,True,560)
    text(x+13,843,"No tool returned an error." if lost else "B's retry setting stays in the file.",26,INK)


if __name__=="__main__":
    img=Image.new("RGB",(1600,1010),"white")
    draw=ImageDraw.Draw(img)
    text(58,50,"ATIF v2.0    /    TWO AGENT TRAJECTORIES    /    SYNTHETIC CASE 07",24,BLUE,True)
    text(55,126,"Both writes succeeded. Which change survived?",56,INK,True)
    draw.line((55,185,1545,185),fill=LINE,width=2)
    text(58,306,"TICK",23,SUB,True)
    for i,k in enumerate((5,6,7)):
        y=346+i*126
        draw.line((55,y,1545,y),fill=LINE,width=2)
        text(57,y+54,str(k),38,INK,True)
    draw.line((853,218,853,878),fill=LINE,width=2)
    lane("timeout",175,"Timeout alone",RED)
    lane("fenced",923,"Queue-aware guard",GREEN)
    text(58,944,"At tick 6, A's copy still matches revision 0. Its claim is already out of date.",33,INK,True)
    img.save(ROOT/"case07.png")
