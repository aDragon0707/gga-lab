"""Post-hoc failure audit. Does not change the frozen benchmark or run a new policy."""
from collections import Counter
from pathlib import Path
import argparse

from challenge import Challenge, Trial, run_one
from tracking import ShapeTracker
from trial3 import verify, read_table, write_table


def diagnose(path,output):
    verify(path)
    rows = []
    for row in read_table(path/"episodes.csv"):
        if row["scene"]!="combined" or row["version"]!="E08" or row["recovered"]!="0":
            continue
        seed = int(row["seed"])
        phases = Counter()
        def capture(t,jpeg,phase,*args):
            phases[phase] += 1
        reproduced,_ = run_one(Trial("combined",seed,"E08"),capture)
        if {k:str(v) for k,v in reproduced.items()}!=row:
            raise ValueError(seed)
        game = Challenge("combined",seed)
        bare = Challenge("vision",seed)
        # Counterfactual only at frame zero: same sprites, spawn and goal.
        bare.pos = game.pos[:]
        if (game.goals != bare.goals or (game.pr,game.gr,game.pcolor,game.gcolor) !=
                (bare.pr,bare.gr,bare.pcolor,bare.gcolor)):
            raise ValueError("Unpaired first frame")
        def found(scene):
            pos,_ = ShapeTracker().detect(scene.view())
            return int(pos is not None and max(abs(pos-scene.pos))<=2)
        rows.append(dict(seed=seed,hits=row["hits"],decisions=row["decisions"],
                         lost=phases["lost"],track=phases["track"],resets=row["resets"],
                         found_frame0=found(game),found_frame0_no_wall=found(bare)))
    write_table(output,rows)
    print("seed, hits, decisions, lost, track, resets, found, found without wall")
    for row in rows:
        print(*row.values())


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    opts = p.parse_args()
    diagnose(opts.run,opts.output)
