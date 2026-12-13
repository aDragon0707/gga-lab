"""Read-only entry point for checking a fresh GGA Lab checkout."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def run(*args):
    print("+ python -B", *args, flush=True)
    subprocess.run([sys.executable, "-B", *args], cwd=ROOT, check=True)


def smoke():
    from challenge import Trial, run_one
    from trial4 import run_one as run_round4
    from trial5 import run_one as run_round5

    with (ROOT / "runs/006-holdout/episodes.csv").open(encoding="utf-8", newline="") as f:
        reference = {(r["scene"], int(r["seed"])): r for r in csv.DictReader(f)
                     if r["version"] == "E08"}
    for scene, seed in (("switch", 3008), ("combined", 3011)):
        result, _ = run_one(Trial(scene, seed, "E08"))
        expected = reference[scene, seed]
        diff = [key for key, value in expected.items() if str(result.get(key)) != value]
        if diff:
            raise ValueError(f"E08 {scene} {seed} mismatched fields: {diff}")
        print(f"E08 {scene} {seed}: {result['hits']}/6, recovered={result['recovered']} (matches archive)",
              flush=True)

    with (ROOT / "runs/008-holdout/episodes.csv").open(encoding="utf-8", newline="") as f:
        examples = {int(r["seed"]): r for r in csv.DictReader(f)
                    if r["version"] == "E10" and r["scene"] == "combined"}
    for seed in (5057, 5086):
        result, _ = run_round4(Trial("combined", seed, "E10"))
        if {k: str(v) for k, v in result.items()} != examples[seed]:
            raise ValueError(f"E10 combined {seed} differs from archive")
        print(f"E10 combined {seed}: {result['hits']}/6, recovered={result['recovered']} (matches archive)",
              flush=True)

    with (ROOT / "runs/010-holdout/episodes.csv").open(encoding="utf-8", newline="") as f:
        e12_examples = {int(r["seed"]): r for r in csv.DictReader(f)
                        if r["version"] == "E12" and r["scene"] == "combined"}
    for seed in (9102, 9004):
        result, _ = run_round5(Trial("combined", seed, "E12"))
        if {k: str(v) for k, v in result.items()} != e12_examples[seed]:
            raise ValueError(f"E12 combined {seed} differs from archive")
        print(f"E12 combined {seed}: {result['hits']}/6, recovered={result['recovered']} (matches archive)",
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Also replay every archived episode")
    args = parser.parse_args()
    extra = ["--full"] if args.full else []
    run("-m", "unittest", "-q")
    run("verify.py", *extra)
    run("runs/004-dev/source/trial3.py", "verify", "runs/004-dev", *extra)
    run("trial3.py", "verify", "runs/005-dev", *extra)
    run("trial3.py", "verify", "runs/006-holdout", "--freeze", "runs/005-dev", *extra)
    if args.full:
        run("trial4.py", "verify", "runs/007-dev", "--full")
        run("trial5.py", "verify", "runs/009-dev", "--full")
    # Verifying the holdout also checks the frozen development archive.
    run("trial4.py", "verify", "runs/008-holdout", "--freeze", "runs/007-dev", *extra)
    run("trial5.py", "verify", "runs/010-holdout", "--freeze", "runs/009-dev", *extra)
    smoke()
    print("PASS: tests, 10 archives, E08/E10/E12 smoke" + (", full replay" if args.full else ""))


if __name__ == "__main__":
    main()
