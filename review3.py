"""Rebuild offline comparisons from actual JPEG observations and archived results."""
import argparse
import base64
import json
from pathlib import Path

from challenge import Trial, run_one, SEEDS
from trial3 import ROOT, LABELS, verify, read_table

STORIES = [
    ("换键恢复", "switch","E06","E07","第 15 秒键位发生变化。观察右侧何时发现方向冲突并恢复追踪。"),
    ("贴墙试按", "wall","E04","E06","角色身旁有短墙。按键无位移可能是被挡住，右侧可以离开受阻的位置再试。"),
    ("颜色变化", "vision","E07","E08","画面改用了另一套配色。右侧在熟悉的配色证据不足时，按形状和运动寻找玩家与目标。"),
    ("综合挑战", "combined","E04","E08","墙角、障碍、换色和第 15 秒换键同时出现。左侧沿用原有识别和按键学习方法。"),
    ("停滞重试", "combined","E08","E09","右侧增加了停滞重试和回退机制。这里展示该机制在综合场景中相对左侧最有利的一局。"),
    ("退步案例", "*","E08","E09","这里展示右侧相对左侧损失最大的一局。额外校准会占用追踪时间，单局无法确定损失的具体原因。"),
]
NAMES = dict(E04="原始基线", E06="受阻重试", E07="冲突校准", E08="形状追踪", E09="停滞恢复")


def record(trial, expected):
    frames = []
    events = []
    def callback(t,jpeg,phase,reply,dt,active,count,changes,known):
        events.extend((when,reason) for when,reason,_ in changes)
        frames.append([t,base64.b64encode(jpeg).decode("ascii"),phase,active,
                       reply.key or reply.tool,dt,count,known])
    row,_ = run_one(trial,callback)
    if expected != {k:str(v) for k,v in row.items()}:
        raise ValueError(f"Replay differs from CSV: {trial}")
    return dict(id=trial.version,name=NAMES[trial.version],events=events,frames=frames,
                hits=row["hits"],recovery=row["recovery_s"],false=row["false_resets"])


def build(path,output):
    verify(path)
    rows = read_table(path/"episodes.csv")
    table = {(r["scene"],int(r["seed"]),r["version"]):r for r in rows}
    clips = []
    for title,scene,a,b,note in STORIES:
        def gain(pair):
            s,n = pair
            return int(table[s,n,b]["hits"])-int(table[s,n,a]["hits"])
        candidates = [(s,n) for s in LABELS if scene=="*" or s==scene for n in SEEDS["holdout"]]
        select = min if scene=="*" else max
        s,n = select(candidates,key=gain)
        tracks = [record(Trial(s,n,v),table[s,n,v]) for v in (a,b)]
        swap = s in ("switch","combined")
        clips.append(dict(title=title,seed=n,scene=LABELS[s],swap=swap,
                          note=note,tracks=tracks,delta=gain((s,n))))
        print(s,n,a,b,[t["hits"] for t in tracks],[t["events"] for t in tracks])
    template = (ROOT/"templates"/"round3.html").read_text(encoding="utf-8")
    with output.open("x",encoding="utf-8") as stream:
        stream.write(template.replace("/*DATA*/",json.dumps(clips,ensure_ascii=False,separators=(",",":"))))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    build(args.run,args.output)
