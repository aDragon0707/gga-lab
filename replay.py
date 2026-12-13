"""Build a portable side-by-side replay using the actual observed JPEG frames."""
import argparse
import base64
import csv
import json
from pathlib import Path

from arena import Case, play
from bench import ROOT
from stress import episode

EXAMPLES = [
    (1500, False, "E03", "E04", "长延迟下提前转向", "标准键位 · 强惯性 · 长尾延迟",
     "两边都预测黄色目标。右侧还估算青色方块在新动作生效前会滑到哪里。"),
    (907, True, "B02", "E02", "用试按识别方向", "变换键位 · 混合场景",
     "右侧先试按四个键，观察实际移动方向。左侧沿用默认键位。两边的开局耗时不同。"),
    (947, True, "E03", "E04", "补偿失效的反例", "变换键位 · 混合场景",
     "这一局右侧少命中两个目标。方向按键中途被替换的次数更多，但还不能据此判断失败原因。"),
    (1520, False, "E04", "E05", "增加模型的代价", "标准键位 · 强惯性 · 长尾延迟",
     "右侧用历史位移估计惯性权重。单局结果不能替代全部配对实验，第二轮总体差异也很小。"),
]

NAMES = {"B02":"默认键位", "E02":"试按后加速", "E03":"预测目标", "E04":"补偿自身位移", "E05":"在线拟合惯性"}


def example(seed, changed, version):
    frames = []
    def record(t, image, phase, reply, dt, active, count):
        frames.append([t, base64.b64encode(image).decode("ascii"), phase,
                       active, reply.key or reply.tool, dt, count])
    if seed < 1500:
        path = "002-holdout"
        row = play(Case("mixed",seed,changed),version,record)
    else:
        path = "003-stress"
        row = episode(seed,changed,"glide","tail",version,record)
    with (ROOT/"runs"/path/"episodes.csv").open(encoding="utf-8",newline="") as stream:
        if {k:str(v) for k,v in row.items()} not in list(csv.DictReader(stream)):
            raise ValueError("Replay does not match recorded experiment")
    return dict(id=version, name=NAMES[version], hits=row["hits"], frames=frames)


def build(dest):
    clips = [dict(title=title, note=note, label=f"Seed {s} · {label}",
                  tracks=[example(s,k,a), example(s,k,b)])
             for s,k,a,b,title,label,note in EXAMPLES]
    text = (ROOT/"templates"/"compare.html").read_text(encoding="utf-8")
    with dest.open("x",encoding="utf-8") as f:
        f.write(text.replace("/*CLIPS*/",json.dumps(clips,ensure_ascii=False,separators=(",",":"))))
    print("OK", len(clips), "pairs", dest.stat().st_size, "bytes")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("output",type=Path)
    build(ap.parse_args().output)
