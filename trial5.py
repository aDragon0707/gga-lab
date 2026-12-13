"""Paired E10 / E12 trials. The evaluator alone can see the simulator state."""
import argparse
import json
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean
from time import perf_counter_ns

import numpy as np
import PIL

from arena import END, delay
from bench import ROOT, digest
from challenge import CHANGE, SCENES, Challenge, Recovery, Trial
from fast_calibration import E12
from trial3 import (LABELS, RESULTS, WORKERS, avg, check, compare, manifest,
                    read_table, write_table)
from wall_tracking import E10

SEEDS = {"dev": range(8000, 8032), "holdout": range(9000, 9128)}
VERSIONS = ("E10", "E12")
SOURCES = (
    "ROUND5.md", "arena.py", "controller.py", "tracking.py", "adaptive.py",
    "challenge.py", "bench.py", "trial3.py", "wall_tracking.py", "trial4.py",
    "fast_calibration.py", "trial5.py",
)
CONTROLLERS = {"E10": E10, "E12": E12}


def tasks(split):
    return [Trial(*args) for args in product(SCENES, SEEDS[split], VERSIONS)]


def run_one(trial):
    game = Challenge(trial.scene, trial.seed)
    brain = CONTROLLERS[trial.version]()
    recovery = Recovery()
    lost = wrong = retries = fixed = mistakes = calibrating = 0
    times, delays = [], []
    while game.tick < END:
        t, jpeg = game.tick, game.view()
        start = perf_counter_ns()
        reply = brain.step(jpeg, t)
        times.append((perf_counter_ns() - start) / 1e6)
        dt = delay(t, reply.fast, trial.seed)
        delays.append(dt * 50)

        span = min(dt, END - t)
        pos = brain.last_interval[1] if brain.last_interval is not None else None
        accurate = pos is not None and max(abs(pos - game.pos)) <= 2
        if t == 0:
            first_ok = int(accurate)
        if pos is None:
            lost += span
        elif not accurate:
            wrong += span
        if getattr(brain.vision, "retried", False):
            retries += 1
            fixed += int(accurate)
            mistakes += int(pos is not None and not accurate)
        if brain.calibrating:
            calibrating += span
        recovery.record(t, len(brain.known) == 4 and tuple(brain.mapping) == game.mapping)
        game.advance(dt)
        if game.tick < END:
            game.install(reply)

    recovery.record(END, len(brain.known) == 4 and tuple(brain.mapping) == game.mapping)
    restored = recovery.recovered is not None
    seconds = recovery.recovered if restored else (END - CHANGE) / 20
    key = dict(scene=trial.scene, seed=trial.seed, version=trial.version)
    row = dict(
        **key,
        hits=len(game.hits),
        zero=int(not game.hits),
        first_ok=first_ok,
        lost_s=lost / 20,
        wrong_s=wrong / 20,
        retries=retries,
        fixed=fixed,
        mistakes=mistakes,
        recovered=int(restored) if game.switch else "",
        recovery_s=seconds if game.switch else "",
        decisions=len(times),
        simulated_ms=round(mean(delays), 3),
        calibration_s=calibrating / 20,
    )
    for i in range(6):
        row[f"w{i+1}"] = int(i in game.hits)
    timing = dict(
        **key,
        step_mean_ms=round(mean(times), 5),
        step_p95_ms=round(float(np.percentile(times, 95)), 5),
    )
    return row, timing


def evaluate(split):
    jobs = tasks(split)
    rows, times = [], []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for job, (row, timing) in zip(jobs, pool.map(run_one, jobs, chunksize=4), strict=True):
            rows.append(row)
            times.append(timing)
            if len(rows) % (len(jobs) // len(SCENES)) == 0:
                print(split, job.scene, len(rows), "/", len(jobs), flush=True)
    return rows, times


def summarize(rows, times, split):
    by_pair = {(r["scene"], int(r["seed"]), r["version"]): r for r in rows}
    check(len(by_pair) == len(rows) == len(tasks(split)), "missing or duplicate episode")
    groups = {v: {s: [by_pair[s, n, v] for n in SEEDS[split]] for s in SCENES}
              for v in VERSIONS}
    rates = {v: {s: np.array([int(r["hits"]) for r in groups[v][s]]) / 6
                 for s in SCENES} for v in VERSIONS}
    diff, lo, hi, clean, passed = compare(rates, "E12", "E10", ("combined",))
    base, new = (groups[v]["combined"] for v in VERSIONS)
    extra = avg(new, "wrong_s") - avg(base, "wrong_s")
    total_e10 = sum(int(r["hits"]) for r in rows if r["version"] == "E10")
    total_e12 = sum(int(r["hits"]) for r in rows if r["version"] == "E12")
    rec_e10 = sum(int(r["recovered"]) for r in base)
    rec_e12 = sum(int(r["recovered"]) for r in new)
    passed = passed and extra <= .10 and total_e12 >= total_e10 and rec_e12 >= rec_e10
    verdict = "开发观察" if split == "dev" else "采用 E12" if passed else "保留 E10"
    lines = [
        f"# E10 与 E12 · {split} · {verdict}", "",
        f"每场景 {len(SEEDS[split])} 个配对种子，共 {len(rows):,} 局本地模拟。每局 6 个目标。", "",
        f"综合场景命中率差 {diff.mean():+.2f} 个百分点，95% 配对区间 [{lo:+.2f}, {hi:+.2f}]。"
        f"胜 / 平 / 负为 {(diff > 0).sum()} / {(diff == 0).sum()} / {(diff < 0).sum()}。"
        f"原混合差 {clean:+.2f} 个百分点，六场景净增 {total_e12 - total_e10:+d} 次，"
        f"综合误定位时间差 {extra:+.4f} 秒。", "",
        "|场景|版本|命中率|首帧正确|校准秒/局|丢失秒/局|误定位秒/局|零命中局|六窗口命中|",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s, v in product(SCENES, VERSIONS):
        batch = groups[v][s]
        zero = sum(int(r["zero"]) for r in batch)
        wins = [sum(int(r[f"w{i}"]) for r in batch) for i in range(1, 7)]
        lines.append(
            f"|{LABELS[s]}|{v}|{rates[v][s].mean():.2%}|{avg(batch,'first_ok'):.2%}|"
            f"{avg(batch,'calibration_s'):.2f}|{avg(batch,'lost_s'):.3f}|"
            f"{avg(batch,'wrong_s'):.4f}|{zero}|{wins}|"
        )
    lines += [
        "", "|场景|版本|换键恢复局数|平均恢复秒数（未恢复计 15 秒）|", "|---|---|---:|---:|",
    ]
    for s, v in product(("switch", "combined"), VERSIONS):
        batch = groups[v][s]
        count = sum(int(r["recovered"]) for r in batch)
        lines.append(f"|{LABELS[s]}|{v}|{count} / {len(batch)}|{avg(batch,'recovery_s'):.2f}|")
    lines += [
        "", "|版本|六场景命中率|模拟延迟 ms|实测 step 均值 ms|各局 P95 均值 ms|",
        "|---|---:|---:|---:|---:|",
    ]
    for v in VERSIONS:
        episodes = [r for r in rows if r["version"] == v]
        tm = [r for r in times if r["version"] == v]
        lines.append(
            f"|{v}|{avg(episodes,'hits') / 6:.2%}|{avg(episodes,'simulated_ms'):.1f}|"
            f"{avg(tm,'step_mean_ms'):.3f}|{avg(tm,'step_p95_ms'):.3f}|"
        )
    lines += ["", "## 综合场景样例", ""]
    for label, i in (
        ("最大增益", int(diff.argmax()) if diff.max() > 0 else None),
        ("最大退步", int(diff.argmin()) if diff.min() < 0 else None),
        ("候选最低分", int(rates["E12"]["combined"].argmin())),
    ):
        if i is None:
            lines.append(f"- 无{label[2:]}样例。")
        else:
            lines.append(f"- {label} · 种子 {base[i]['seed']} · 命中 {base[i]['hits']} → {new[i]['hits']}。")
    return "\n".join(lines) + "\n"


def fingerprints():
    return {f: digest(ROOT / f) for f in SOURCES}


def frozen_reference(split, freeze):
    if split == "dev":
        check(freeze is None, "dev does not accept --freeze")
        return None
    check(split == "holdout" and freeze is not None, "holdout requires --freeze DEV")
    check(manifest(freeze)["split"] == "dev", "expected dev archive")
    verify(freeze)
    return digest(freeze / "manifest.json")


def run(split, dest, freeze=None):
    sources = fingerprints()
    ref = frozen_reference(split, freeze)
    dest.mkdir(parents=True, exist_ok=False)
    rows, times = evaluate(split)
    check(sources == fingerprints(), "source changed during run")
    write_table(dest / "episodes.csv", rows)
    write_table(dest / "timing.csv", times)
    report = summarize(rows, times, split)
    (dest / "summary.md").write_text(report, encoding="utf-8", newline="\n")
    info = dict(
        split=split,
        n=len(rows),
        sources=sources,
        dev_manifest=ref,
        results={f: digest(dest / f) for f in RESULTS},
        workers=WORKERS,
        python=platform.python_version(),
        numpy=np.__version__,
        pillow=PIL.__version__,
        arguments=sys.argv[1:],
    )
    (dest / "manifest.json").write_text(json.dumps(info, indent=2) + "\n",
                                        encoding="utf-8", newline="\n")
    print(report)


def verify(dest, freeze=None, full=False):
    info = manifest(dest)
    split = info["split"]
    check(info["dev_manifest"] == frozen_reference(split, freeze), "dev mismatch")
    check(info["sources"] == fingerprints(), "source mismatch")
    check(info["results"] == {f: digest(dest / f) for f in RESULTS}, "file mismatch")
    rows = read_table(dest / "episodes.csv")
    times = read_table(dest / "timing.csv")
    jobs = tasks(split)
    check(len(jobs) == len(rows) == len(times) == info["n"], "row count")
    for job, row, tm in zip(jobs, rows, times):
        for item in (row, tm):
            check(Trial(item["scene"], int(item["seed"]), item["version"]) == job, job)
        hits, retries = int(row["hits"]), int(row["retries"])
        check(0 <= hits <= 6 and int(row["zero"]) == int(hits == 0), job)
        check(hits == sum(int(row[f"w{i}"]) for i in range(1, 7)), job)
        check(row["first_ok"] in ("0", "1"), job)
        check(0 <= float(row["calibration_s"]) <= 30, job)
        check(0 <= float(row["lost_s"]) <= 30 - float(row["wrong_s"]) <= 30, job)
        check(0 <= int(row["fixed"]) <= retries - int(row["mistakes"]) <= retries <= int(row["decisions"]), job)
        check(all(0 < float(tm[k]) < float("inf") for k in ("step_mean_ms", "step_p95_ms")), job)
    check(summarize(rows, times, split) == (dest / "summary.md").read_text(encoding="utf-8"),
          "summary mismatch")
    if full:
        replay, _ = evaluate(split)
        for old, new in zip(rows, replay, strict=True):
            check(old == {k: str(v) for k, v in new.items()}, (old, new))
    print("OK", split, len(rows), "replayed" if full else "checked", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("dev", "holdout", "verify"))
    parser.add_argument("dest", type=Path)
    parser.add_argument("--freeze", type=Path, metavar="DEV")
    parser.add_argument("--full", action="store_true", help="Replay and compare deterministic fields")
    args = parser.parse_args()
    if args.mode == "verify":
        verify(args.dest, args.freeze, args.full)
    else:
        if args.full:
            parser.error("--full is only valid for verify")
        run(args.mode, args.dest, args.freeze)
