"""Build a standalone comparison of four audited holdout episodes."""
import argparse
import base64
import json
from pathlib import Path

from arena import END, delay
from bench import ROOT
from challenge import Challenge
from trial3 import check, read_table
from trial4 import CONTROLLERS, VERSIONS, verify


# Post-hoc examples only. No policy or evaluation code imports this file.
STORIES = (
    (5057, "最大进步", 0, "开局就是分叉点。E08 始终在等玩家出现，E10 从第一帧开始试按，命中后五个目标。"),
    (5086, "最大退步", 28, "1.4 秒与 3.2 秒，E10 找回玩家并继续试按。它先进入追踪，却错过第 2 和第 4 个目标。"),
    (5010, "仍然看不见", 0, "首帧清理后的方块填充率为 92.42%，低于 93% 门槛。两版都没有进入追踪，仍各命中一次。"),
    (5031, "看见却走错", 332, "16.6 秒，两版都开始重新校准。到终局，四个键里仍有两个方向错误。观察已确认的键与实际正确的键。"),
)


def record(row):
    seed, version = int(row["seed"]), row["version"]
    game, agent = Challenge("combined", seed), CONTROLLERS[version]()
    frames, markers = [], []
    lost = fixed = 0
    while game.tick < END:
        t, jpeg = game.tick, game.view()
        count = len(agent.events)
        reply = agent.step(jpeg, t)
        dt = delay(t, reply.fast, seed)
        if len(agent.events) > count:
            markers.append([t, version + " 重校准"])
        if agent.phase == "lost":
            lost += min(dt, END - t)
        retried = getattr(agent.vision, "retried", False)
        found = retried and agent.last_interval is not None
        if found:
            if fixed == 0:
                markers.append([t, "首次找回"])
            fixed += 1
        correct = sum(d == game.mapping[k] for k, d in agent.known.items())
        frames.append(dict(t=t, jpeg=base64.b64encode(jpeg).decode("ascii"),
                           phase=agent.phase, key=reply.key, found=found,
                           known=len(agent.known), correct=correct, hits=len(game.hits)))
        game.advance(dt)
        if game.tick < END:
            game.install(reply)
    actual = (len(game.hits), len(frames), lost / 20, fixed)
    expected = (int(row["hits"]), int(row["decisions"]), float(row["lost_s"]), int(row["fixed"]))
    check(actual == expected and not int(row["mistakes"]), (seed, version, actual, expected))
    return dict(version=version, frames=frames, markers=markers, windows=game.hits, lost=lost / 20)


def build(output):
    path = ROOT / "runs/008-holdout"
    verify(path, ROOT / "runs/007-dev")
    rows = {(int(r["seed"]), r["version"]): r for r in read_table(path / "episodes.csv")
            if r["scene"] == "combined"}
    clips = []
    for seed, label, tick, note in STORIES:
        tracks = [record(rows[seed, v]) for v in VERSIONS]
        clips.append(dict(seed=seed, label=label, start=tick, note=note, tracks=tracks))
        print(seed, *(t["windows"] for t in tracks))
    page = (ROOT / "templates/round4.html").read_text(encoding="utf-8")
    data = json.dumps(clips, ensure_ascii=False, separators=(",", ":"))
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(page.replace("/*DATA*/", data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
