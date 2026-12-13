"""Paired evaluation with a frozen dev/holdout contract. No network access."""
import argparse
import csv
import json
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np
import PIL

from bench import ROOT, digest
from challenge import SCENES, SEEDS, VERSIONS, Trial, run_one

TARGETS = {"E06":("corner","wall"), "E07":("switch",), "E08":("vision",), "E09":("combined",)}
LABELS = dict(zip(SCENES, ("原混合","墙角","局部障碍","换键","视觉变化","综合")))
SOURCES = ("ROUND3.md","arena.py","bench.py","controller.py","tracking.py",
           "adaptive.py","challenge.py","trial3.py")
RESULTS = ("episodes.csv","timing.csv","summary.md")
WORKERS = 5


def fingerprints():
    return {f:digest(ROOT/f) for f in SOURCES}


def tasks(split):
    return [Trial(s,n,v) for s,n,v in product(SCENES,SEEDS[split],VERSIONS)]


def evaluate(split):
    jobs = tasks(split)
    rows, timings = [], []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for j,(row,timing) in enumerate(pool.map(run_one,jobs,chunksize=3),1):
            rows.append(row)
            timings.append(timing)
            if j % (len(jobs)//6) == 0:
                print(split,jobs[j-1].scene,j,len(jobs),flush=True)
    return rows,timings


def write_table(path, rows):
    with path.open("x",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def metrics(rows, split):
    lookup = {(r["version"],r["scene"],int(r["seed"])):int(r["hits"]) for r in rows}
    check(len(rows)==len(lookup)==len(tasks(split)), "missing or duplicate condition")
    return {v:{s:np.array([lookup[v,s,n] for n in SEEDS[split]])/6
               for s in SCENES} for v in VERSIONS}


def compare(values, a, b, scenes):
    diff = np.mean([values[a][s]-values[b][s] for s in scenes],axis=0)*100
    samples = np.random.default_rng(314159).choice(diff,size=(10000,len(diff))).mean(axis=1)
    lo,hi = np.percentile(samples,[2.5,97.5])
    clean = (values[a]["mixed"]-values[b]["mixed"]).mean()*100
    passed = diff.mean() >= 5 and lo > 0 and clean >= -3
    return diff,lo,hi,clean,passed


def avg(rows, field):
    return mean(float(r[field]) for r in rows)


def summary(rows, timings, split):
    values = metrics(rows,split)
    title = "开发组" if split == "dev" else "留出组"
    lines = [f"# 第三轮 · {title}","",
             f"每个场景 {len(SEEDS[split])} 条轨迹，{len(rows)} 条版本记录。每局 6 个目标，以下均为本地模拟。","",
             "## 命中率","", "|版本|"+"|".join(LABELS.values())+"|等权平均|",
             "|---|"+"---:|"*7]
    for v in VERSIONS:
        rates = [values[v][s].mean() for s in SCENES]
        lines.append("|"+v+"|"+"|".join(f"{x:.2%}" for x in rates+[mean(rates)])+"|")
    lines += ["","## 相邻版本配对差（百分点）","",
              "先在每个种子内对目标场景等权平均。重抽种子 10,000 次，报告 95% 区间。胜平负按种子计。","",
              "|比较|目标|平均差|区间|原混合差|原混合对 E04|胜 / 平 / 负|门槛|",
              "|---|---|---:|---:|---:|---:|---:|---|"]
    for a,b in zip(VERSIONS[1:],VERSIONS):
        d,lo,hi,clean,passed = compare(values,a,b,TARGETS[a])
        vs4 = (values[a]["mixed"]-values["E04"]["mixed"]).mean()*100
        label = "开发观察" if split=="dev" else "通过" if passed else "未通过"
        lines.append(f"|{a} − {b}|{'、'.join(LABELS[s] for s in TARGETS[a])}|{d.mean():+.2f}|"
                     f"[{lo:+.2f}, {hi:+.2f}]|{clean:+.2f}|{vs4:+.2f}|"
                     f"{(d>1e-9).sum()} / {(abs(d)<=1e-9).sum()} / {(d< -1e-9).sum()}|{label}|")
    lines += ["","## 方向判断与探索","",
              "未知和已识别错误都以全部键为分母。实际错误包含默认猜测。计数为全组总数。","",
              "|版本|零命中率|已识别错误|未知|实际错误|无效试按 / 试按|误校准 / 重校准|停滞触发|回退|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for v in VERSIONS:
        batch = [r for r in rows if r["version"]==v]
        def total(col):
            return sum(int(r[col]) for r in batch)
        lines.append(f"|{v}|{avg(batch,'zero'):.1%}|{avg(batch,'wrong')/4:.1%}|{avg(batch,'unknown')/4:.1%}|"
                     f"{avg(batch,'effective_wrong')/4:.1%}|{total('ineffective')} / {total('probes')}|"
                     f"{total('false_resets')} / {total('resets')}|{total('stalls')}|{total('rollbacks')}|")
    lines += ["","## 换键恢复","",
              "第 15 秒换键。所有方向均已识别且连续正确 1 秒才算恢复。未恢复按 15 秒计入平均。","",
              "|场景|版本|恢复率|平均恢复秒数|重校准次数|回退次数|","|---|---|---:|---:|---:|---:|"]
    for scene,v in product(("switch","combined"),VERSIONS):
        batch = [r for r in rows if r["version"]==v and r["scene"]==scene]
        lines.append(f"|{LABELS[scene]}|{v}|{avg(batch,'recovered'):.1%}|{avg(batch,'recovery_s'):.2f}|"
                     f"{sum(int(r['resets']) for r in batch)}|{sum(int(r['rollbacks']) for r in batch)}|")
    lines += ["","## 耗时（毫秒）","",
              "先计算每局 step 均值、P95，再等权平均。实测包含解码和控制，受本机并行负载影响，"
              "不含环境绘制。模拟值独立设定。","",
              "|版本|模拟时延|实测均值|各局 P95 均值|","|---|---:|---:|---:|"]
    for v in VERSIONS:
        batch = [r for r in rows if r["version"]==v]
        time = [r for r in timings if r["version"]==v]
        lines.append(f"|{v}|{avg(batch,'simulated_ms'):.1f}|{avg(time,'step_mean_ms'):.3f}|{avg(time,'step_p95_ms'):.3f}|")
    return "\n".join(lines)+"\n"


def manifest(path):
    return json.loads((path/"manifest.json").read_text(encoding="utf-8"))


def run(split,dest,freeze):
    sources = fingerprints()
    ref = None
    if split == "holdout":
        check(freeze is not None,"--freeze requires the completed dev directory")
        dev = manifest(freeze)
        check(dev["split"]=="dev" and dev["sources"]==sources,"source does not match frozen dev run")
        ref = digest(freeze/"manifest.json")
    dest.mkdir(exist_ok=False,parents=True)
    rows,timing = evaluate(split)
    check(sources==fingerprints(),"source changed during run")
    write_table(dest/"episodes.csv",rows)
    write_table(dest/"timing.csv",timing)
    report = summary(rows,timing,split)
    (dest/"summary.md").write_text(report,encoding="utf-8")
    info = dict(split=split, n=len(rows), sources=sources, dev_manifest=ref,
                results={f:digest(dest/f) for f in RESULTS},python=platform.python_version(),
                numpy=np.__version__,pillow=PIL.__version__,workers=WORKERS,
                arguments=sys.argv[1:])
    (dest/"manifest.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")
    print(report,flush=True)


def verify(dest,full=False):
    info = manifest(dest)
    split = info["split"]
    check(info["sources"]==fingerprints(),"source mismatch")
    check(info["results"]=={f:digest(dest/f) for f in RESULTS},"file mismatch")
    rows = read_table(dest/"episodes.csv")
    timing = read_table(dest/"timing.csv")
    expected = tasks(split)
    check(len(rows)==len(timing)==len(expected)==info["n"],"row count")
    for job,row,tm in zip(expected,rows,timing):
        for record in (row,tm):
            check(Trial(record["scene"],int(record["seed"]),record["version"])==job,job)
        check(0<=int(row["hits"])<=6 and int(row["wrong"])+int(row["unknown"])<=4,job)
        check(float(tm["step_mean_ms"])>0 and float(tm["step_p95_ms"])>0,job)
    check(summary(rows,timing,split)==(dest/"summary.md").read_text(encoding="utf-8"),"report mismatch")
    if full:
        regenerated,_ = evaluate(split)
        for old,new in zip(rows,regenerated):
            check(old=={k:str(v) for k,v in new.items()},(old,new))
    print("OK",split,len(rows),"replayed" if full else "checked",flush=True)


if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=("dev","holdout","verify"))
    parser.add_argument("dest",type=Path)
    parser.add_argument("--freeze",type=Path)
    parser.add_argument("--full",action="store_true")
    args = parser.parse_args()
    if args.mode=="verify":
        verify(args.dest,args.full)
        if args.freeze:
            check(manifest(args.dest)["dev_manifest"]==digest(args.freeze/"manifest.json"),"dev mismatch")
    else:
        run(args.mode,args.dest,args.freeze)
