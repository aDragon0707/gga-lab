"""Compare two simulator policies on identical, isolated seed/scene pairs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def compare_episodes(paths, baseline, candidate, *, bootstrap=5000, allow_historical=False,
                     expected_seeds=None, expected_scenes=None):
    if baseline == candidate or bootstrap < 100:
        raise ValueError("need two distinct policies and at least 100 bootstrap samples")
    grouped = {}
    for path in paths:
        with Path(path).open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                version = row["version"]
                if version not in (baseline, candidate):
                    continue
                seed = int(row["seed"])
                if not allow_historical and seed <= 9127:
                    raise ValueError(f"seed {seed} is not a new evaluation seed")
                wins = [int(row[f"w{i}"]) for i in range(1, 7)]
                hits = int(row["hits"])
                if not all(i in (0, 1) for i in wins) or sum(wins) != hits:
                    raise ValueError(f"inconsistent hit counts in {row['scene']}/{seed}/{version}")
                key = (row["scene"], seed)
                pair = grouped.setdefault(key, {})
                if version in pair:
                    raise ValueError(f"duplicate episode {key}/{version}")
                pair[version] = hits
    if not grouped:
        raise ValueError("no episodes for either requested policy")
    if any(len(pair) != 2 for pair in grouped.values()):
        raise ValueError("missing baseline/candidate partner; no inner join is allowed")
    if (expected_seeds is None) != (expected_scenes is None):
        raise ValueError("provide both expected seeds and expected scenes")
    if expected_seeds is not None:
        expected = {(scene, seed) for scene in expected_scenes for seed in expected_seeds}
        if set(grouped) != expected:
            raise ValueError("observed keys differ from the declared seed/scene grid")
    result = summarize(grouped, baseline, candidate, bootstrap)
    result["grid_scope"] = "declared grid" if expected_seeds is not None else "observed grid only"
    return result


def summarize(grouped, baseline, candidate, bootstrap):
    scenes = sorted({s for s, _ in grouped})
    seeds = sorted({n for _, n in grouped})
    if len(seeds) < 2 or len(grouped) != len(scenes) * len(seeds):
        raise ValueError("need a complete cross-product of scenes and at least two seeds")
    left = np.array([[grouped[s, n][baseline] for s in scenes] for n in seeds])
    right = np.array([[grouped[s, n][candidate] for s in scenes] for n in seeds])
    delta = right - left
    rng = np.random.default_rng(33172)
    # A seed is reused across scenes. Resample entire seed blocks, not independent rows.
    scene_draws = np.empty((bootstrap, len(scenes)))
    for start in range(0, bootstrap, 256):
        batch = min(256, bootstrap - start)
        indices = rng.integers(0, len(seeds), (batch, len(seeds)))
        scene_draws[start:start + batch] = delta[indices].mean(axis=1) * (100 / 6)

    def stats(a, b, interval):
        d = b - a
        return {
            "baseline_hit_pct": float(a.mean() * (100 / 6)),
            "candidate_hit_pct": float(b.mean() * (100 / 6)),
            "delta_pp": float(d.mean() * (100 / 6)),
            "paired_95pct_interval_pp": [float(x) for x in np.quantile(interval, (.025, .975))],
            "wins": int((d > 0).sum()),
            "ties": int((d == 0).sum()),
            "losses": int((d < 0).sum()),
        }

    return {
        "scope": "local simulator; not Kaggle scores",
        "baseline": baseline, "candidate": candidate,
        "seed_count": len(seeds), "episode_pairs": len(grouped),
        "bootstrap_samples": bootstrap,
        "overall": stats(left, right, scene_draws.mean(axis=1)),
        "by_scene": {s: stats(left[:, i], right[:, i], scene_draws[:, i])
                     for i, s in enumerate(scenes)},
    }


def seed_range(text):
    try:
        start, stop = map(int, text.split(":"))
        if stop - start < 2:
            raise ValueError()
        return range(start, stop)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use START:STOP (exclusive) for at least two seeds") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("csv", nargs="+")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--allow-historical", action="store_true",
                        help="Permit archive replay; never use old seeds to tune a new candidate.")
    parser.add_argument("--expect-seeds", type=seed_range, metavar="START:STOP")
    parser.add_argument("--expect-scenes", nargs="+", metavar="SCENE")
    args = parser.parse_args()
    try:
        result = compare_episodes(args.csv, args.baseline, args.candidate,
                                  bootstrap=args.bootstrap,
                                  allow_historical=args.allow_historical,
                                  expected_seeds=args.expect_seeds, expected_scenes=args.expect_scenes)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
