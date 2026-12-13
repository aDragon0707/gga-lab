"""Recompute summaries, check manifests, optionally replay every trial."""
import argparse
import csv
from itertools import product
import json
from pathlib import Path

import bench
import stress
from arena import cases, play


def check(cond, context):
    if not cond:
        raise ValueError(context)


def verify(path, full=False):
    data = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    for folder, field in ((bench.ROOT,"sha256"),(path,"results")):
        for name,digest in data[field].items():
            check(bench.digest(folder/name) == digest, f"Changed file: {folder/name}")
    with (path/"episodes.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    split = data["split"]
    if split == "stress":
        configs = product(stress.SEEDS, (False,True), stress.PROFILES, stress.CLOCKS, stress.VERSIONS)
        tasks = {(str(s),"changed" if k else "normal",p,t,v):(s,k,p,t,v)
                 for s,k,p,t,v in configs}
        fields = ["seed","keys","physics","clock","version"]
        runner = stress.episode
        summary = stress.summarize(rows)
    else:
        tasks = {(c.label,v):(c,v) for c in cases(split) for v in bench.VARIANTS}
        fields = ["case","version"]
        runner = play
        summary = bench.summarize(rows, split)
    check(summary == (path/"summary.md").read_text(encoding="utf-8"), "summary "+split)
    seen = set()
    for r in rows:
        key = tuple(r[f] for f in fields)
        check(key in tasks and key not in seen, key)
        seen.add(key)
        check(0 <= int(r["hits"]) <= 6, key)
        if full:
            generated = {k:str(v) for k,v in runner(*tasks[key]).items()}
            check(generated == r, (key,generated,r))
    check(seen == set(tasks), "missing cases")
    print(split, len(rows), "replayed" if full else "checked", flush=True)
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument("directories", nargs="*", type=Path)
    options = parser.parse_args()
    targets = options.directories or [bench.ROOT/"runs"/x for x in
                                      ("001-dev","002-holdout","003-stress")]
    print("OK", sum(verify(p, options.full) for p in targets))
