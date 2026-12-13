"""Run frozen, paired experiments. Each run gets a new directory."""
import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path
from statistics import mean

import numpy as np
import PIL

from arena import cases, play
from controller import VARIANTS

PAIRS = (("B01", "B00"), ("B02", "B01"), ("E01", "B01"), ("E02", "E01"),
         ("E02", "B02"), ("E03", "E02"), ("E04", "E03"))
ROOT = Path(__file__).resolve().parent


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def summarize(rows, split):
    lines = ["# " + ("开发组" if split == "dev" else "留出组") + " · 本地命中率",
             "", "命中率按每局 6 个目标计算。首中耗时在未命中时记 30 秒。时延为模拟值。", "",
             "|版本|局数|总命中|命中率|标准键位|变换键位|零命中局|平均首中秒|平均决策数|平均耗时 ms|平均截断次数|平均方向错误数|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    values = {}
    for version in VARIANTS:
        part = [r for r in rows if r["version"] == version]
        def avg(col):
            return mean(float(r[col]) for r in part)
        groups = {}
        for group in ("normal", "changed"):
            groups[group] = {r["case"]: int(r["hits"]) for r in part if r["keys"] == group}
        values[version] = groups
        rates = [mean(d.values())/6 for d in groups.values()]
        wrong = "—" if version == "B00" else f"{avg('wrong_axes'):.2f}"
        lines.append(f"|{version}|{len(part)}|{sum(int(r['hits']) for r in part)}|"
                     f"{avg('hits')/6:.1%}|{rates[0]:.1%}|{rates[1]:.1%}|{avg('zero'):.1%}|"
                     f"{avg('first_s'):.2f}|{avg('decisions'):.1f}|{avg('latency_ms'):.1f}|"
                     f"{avg('interrupts'):.1f}|{wrong}|")
    lines += ["", "## 配对变化", "",
              "以百分点为单位。按键位分层，在每层内对同一局的差值重抽 10,000 次。"
              "区间未校正多重比较，不能外推到其他游戏。胜平负按局计。", "",
              "|实验 − 对照|平均差|95% bootstrap 区间|标准键位|变换键位|胜 / 平 / 负|预设门槛|",
              "|---|---:|---:|---:|---:|---:|---|"]
    for a, b in PAIRS:
        rng = np.random.default_rng(314159)
        deltas = []
        for group in ("normal", "changed"):
            x, y = values[a][group], values[b][group]
            assert x.keys() == y.keys()
            deltas.append(np.array([x[k]-y[k] for k in sorted(x)]) * (100/6))
        delta = np.concatenate(deltas)
        boots = [rng.choice(d, size=(10000, len(d))).mean(axis=1) for d in deltas]
        lo, hi = np.percentile(np.mean(boots, axis=0), [2.5, 97.5])
        normal, changed = [d.mean() for d in deltas]
        outcome = "开发观察"
        if split == "holdout":
            outcome = "通过" if delta.mean() >= 3 and min(normal, changed) >= -5 else "未通过"
        lines.append(f"|{a} − {b}|{delta.mean():+.2f}|[{lo:+.2f}, {hi:+.2f}]|"
                     f"{normal:+.2f}|{changed:+.2f}|{sum(delta>0)} / {sum(delta==0)} / {sum(delta<0)}|{outcome}|")
    lines += ["", "## 各场景命中率", "", "|场景|" + "|".join(VARIANTS) + "|",
              "|---|" + "---:|"*len(VARIANTS)]
    for game in sorted({r["game"] for r in rows}):
        rates = [mean(int(r["hits"]) for r in rows if r["game"] == game and r["version"] == v)/6
                 for v in VARIANTS]
        lines.append("|" + game + "|" + "|".join(f"{x:.1%}" for x in rates) + "|")
    return "\n".join(lines) + "\n"


def run(split, dest):
    dest.mkdir(exist_ok=False, parents=True)
    fixed = {f: digest(ROOT / f) for f in ("arena.py", "controller.py", "bench.py", "PLAN.md")}
    rows = []
    for version in VARIANTS:
        batch = [play(c, version) for c in cases(split)]
        rows += batch
        print(version, len(batch), sum(r["hits"] for r in batch), flush=True)
    with (dest/"episodes.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = summarize(rows, split)
    (dest/"summary.md").write_text(report, encoding="utf-8")
    info = dict(split=split, python=platform.python_version(), pillow=PIL.__version__,
                numpy=np.__version__, command="python -B bench.py " + split + " " + dest.as_posix(),
                sha256=fixed, results={f:digest(dest/f) for f in ("episodes.csv","summary.md")})
    (dest/"manifest.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=("dev", "holdout"))
    ap.add_argument("dest", type=Path, help="New directory, never overwritten")
    args = ap.parse_args()
    run(args.split, args.dest)
