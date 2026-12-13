"""Robustness experiment. See STRESS.md for the frozen design."""
import argparse
import csv
import json
import sys
from pathlib import Path
from random import Random
from statistics import mean, median

import numpy as np
import PIL
from arena import Arena, Case, END, delay
from bench import ROOT, digest
from controller import Controller, AXES, KEYS


class Momentum(Controller):
    """E03 with E04's motion estimate blended with recent observed velocity."""
    def __init__(self):
        super().__init__("E03")
        self.history = None
        self.cross = 0.
        self.squares = 4.

    def decide(self, pos, goal, tick):
        raw = pos
        active = self.issued
        if pos is None or not active.fast or not self.samples:
            self.history = None
            return super().decide(pos, goal, tick)

        speed = median(self.samples)
        previous_v = np.zeros(2)
        clock = list(self.clock)
        if self.prev:
            clock = (clock + [tick - self.prev[0]])[-8:]
        if self.history is not None:
            t0, start, u, prior_v, duration = self.history
            dt = tick - t0
            previous_v = (pos - start) / dt
            base = u * min(1., duration / dt)
            feature = prior_v - base
            # Fit v(t) - base = weight * (v(t-1) - base), with forgetting.
            self.cross = .92*self.cross + float(feature @ (previous_v - base))
            self.squares = .92*self.squares + float(feature @ feature)

        u = np.zeros(2)
        if active.key:
            u = speed * np.array(AXES[self.mapping[KEYS.index(active.key)]])
        self.history = (tick, raw, u, previous_v, active.ticks)
        weight = max(0., min(.9, self.cross/self.squares))
        ahead = float(median(clock)) if clock else 4.
        expected = u * min(1., active.ticks / ahead)
        predicted = raw + ahead * (expected + weight * (previous_v - expected))
        return super().decide(predicted, goal, tick)


VERSIONS = ("E03", "E04", "E05")
PROFILES = ("direct", "glide")
CLOCKS = ("regular", "tail")
SEEDS = range(1500, 1524)


def elapsed(tick, fast, seed, clock):
    if clock == "regular" or not fast:
        return delay(tick, fast, seed)
    p = Random(seed * 10000 + tick).random()
    return 4 if p < .4 else 8 if p < .75 else 12


def episode(seed, changed, physics, clock, version, capture=None):
    game = Arena(Case("mixed", seed, changed))
    game.drag = 0 if physics == "direct" else .78
    brain = Momentum() if version == "E05" else Controller(version)
    latencies = []
    while game.tick < END:
        jpeg = game.view()
        answer = brain.step(jpeg, game.tick)
        dt = elapsed(game.tick, answer.fast, seed, clock)
        latencies.append(dt * 50)
        if capture is not None:
            capture(game.tick, jpeg, brain.phase, answer, dt,
                    game.running.key if game.until > game.tick else "", len(game.hits))
        game.advance(dt)
        if game.tick < END:
            game.install(answer)
    return dict(seed=seed, keys="changed" if changed else "normal",
                physics=physics, clock=clock, version=version, hits=len(game.hits),
                interrupts=game.interruptions, decisions=len(latencies),
                latency_ms=round(mean(latencies), 2),
                wrong_axes=sum(a != b for a, b in zip(brain.mapping, game.mapping)))


def summarize(rows):
    lines = ["# 第二轮 · 延迟和惯性", "", "每个版本 192 局，24 条不同的目标轨迹。"
             "常规和长尾均为模拟时延。命中率的分母为每局 6 个目标。", "",
             "|版本|命中总数|命中率|零命中率|平均截断次数|平均耗时 ms|平均方向错误数|",
             "|---|---:|---:|---:|---:|---:|---:|"]
    scores = {}
    for version in VERSIONS:
        group = [r for r in rows if r["version"] == version]
        part = {(int(r["seed"]), r["keys"], r["physics"], r["clock"]):int(r["hits"])
                for r in group}
        assert len(part) == len(group) == 8*len(SEEDS)
        scores[version] = np.array([[[[part[s, k, p, c] for k in ("normal", "changed")]
                                    for c in CLOCKS] for p in PROFILES] for s in SEEDS])
        def avg(name):
            return mean(float(r[name]) for r in group)
        zero = sum(v==0 for v in part.values()) / len(part)
        lines.append(f"|{version}|{sum(part.values())}|{avg('hits')/6:.2%}|{zero:.2%}|"
                     f"{avg('interrupts'):.1f}|{avg('latency_ms'):.1f}|{avg('wrong_axes'):.2f}|")
    lines += ["", "## 分组命中率", "", "|惯性|时延|E03|E04|E05|E04 − E03（百分点）|E05 − E04（百分点）|",
              "|---|---|---:|---:|---:|---:|---:|"]
    for i, p in enumerate(("无", "有")):
        for j, c in enumerate(("常规", "长尾")):
            a,b,d = [v[:,i,j,:].mean()/6 for v in scores.values()]
            lines.append(f"|{p}|{c}|{a:.2%}|{b:.2%}|{d:.2%}|{100*(b-a):+.2f}|{100*(d-b):+.2f}|")
    lines += ["", "## 配对差（百分点）", "", "按 24 个种子整组重抽 10,000 次，保留同一条轨迹的全部条件。", "",
              "|比较|均值|95% bootstrap 区间|标准键位|变换键位|胜 / 平 / 负|预设门槛|",
              "|---|---:|---:|---:|---:|---:|---|"]
    for a,b in (("E04","E03"),("E05","E04")):
        d = (scores[a]-scores[b])*(100/6)
        per_seed = d.mean(axis=(1,2,3))
        sample = np.random.default_rng(101).choice(per_seed, size=(10000,len(SEEDS)))
        lo,hi = np.percentile(sample.mean(axis=1), [2.5,97.5])
        ok = d.mean() >= 3 and lo > 0 and d.mean(axis=(0,3)).min() >= -5
        lines.append(f"|{a} − {b}|{d.mean():+.2f}|[{lo:+.2f}, {hi:+.2f}]|{d[:,:,:,0].mean():+.2f}|"
                     f"{d[:,:,:,1].mean():+.2f}|{(d>0).sum()} / {(d==0).sum()} / {(d<0).sum()}|"
                     f"{'通过' if ok else '未通过'}|")
    return "\n".join(lines)+"\n"


def run(dest):
    dest.mkdir(exist_ok=False, parents=True)
    hashes = {f:digest(ROOT/f) for f in ("stress.py","controller.py","arena.py","bench.py","STRESS.md")}
    rows = []
    for seed in SEEDS:
        for changed in (False, True):
            for physics in PROFILES:
                for clock in CLOCKS:
                    for version in VERSIONS:
                        rows.append(episode(seed,changed,physics,clock,version))
        print("finished",seed,flush=True)
    with (dest/"episodes.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = summarize(rows)
    (dest/"summary.md").write_text(report, encoding="utf-8")
    info = dict(split="stress", python=sys.version.split()[0], pillow=PIL.__version__,
                numpy=np.__version__, command="python -B stress.py " + dest.as_posix(),
                sha256=hashes, results={f:digest(dest/f) for f in ("episodes.csv","summary.md")})
    (dest/"manifest.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    run(parser.parse_args().dest)
