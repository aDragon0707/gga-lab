"""Local evaluation only. The policy receives JPEG bytes and a frame index."""
from dataclasses import dataclass
from io import BytesIO
from random import Random
from statistics import mean
from time import perf_counter_ns

import numpy as np
from PIL import Image, ImageDraw

from adaptive import Adaptive
from arena import Arena, Case, END, HEIGHT, WIDTH, delay
from controller import Controller, direction

SCENES = ("mixed", "corner", "wall", "switch", "vision", "combined")
VERSIONS = ("E04", "E06", "E07", "E08", "E09")
SEEDS = {"dev":range(2000,2024), "holdout":range(3000,3048)}
CHANGE = END//2


@dataclass(frozen=True)
class Trial:
    scene: str
    seed: int
    version: str


class Challenge(Arena):
    def __init__(self, scene, seed):
        super().__init__(Case("mixed", seed, bool(seed % 2)))
        self.switch = scene in ("switch", "combined")
        self.rotated = tuple((d + (1 if Random(seed+40000).getrandbits(1) else 3)) % 4
                             for d in self.mapping)
        self.visual = scene in ("vision", "combined")
        self.wall = None
        if scene in ("corner", "combined"):
            rand = Random(seed+50000)
            self.pos = [rand.choice((6., WIDTH-6.)), rand.choice((6., HEIGHT-6.))]
        if scene in ("wall", "combined"):
            x, y = self.pos
            sign = (1 if x < WIDTH/2 else -1) if scene == "combined" else Random(seed+20000).choice((-1,1))
            self.wall = (x + 6*sign, max(y-18,0), min(y+18, HEIGHT-1))
        if self.wall or self.visual:
            rand = Random(seed+70000)
            self.pcolor, self.gcolor = "#21e3ef", "#ffda36"
            self.pr, self.gr = 4,5
            bg = "#101b2a"
            if self.visual:
                self.pcolor, self.gcolor = rand.sample(
                    ["#f14d97", "#9766fb", "#68fa80", "#f48b43", "#38a1ff", "#e571f0"], 2)
                self.pr, self.gr = rand.randint(3,5), rand.randint(4,6)
                bg = tuple(rand.randint(8,55) for _ in range(3))
            self.background = Image.new("RGB",(WIDTH,HEIGHT),bg)
            draw = ImageDraw.Draw(self.background)
            step = rand.randint(9,22) if self.visual else 16
            for x in range(8,WIDTH,step):
                for y in range(8,HEIGHT,step):
                    draw.point((x,y),fill="#54647c")
            if self.visual:
                for _ in range(14):
                    x, y = rand.randrange(WIDTH), rand.randrange(HEIGHT)
                    draw.line((x,y,x+rand.randint(2,15),y),fill="#425065")
            if self.wall:
                x, lo, hi = self.wall
                draw.rectangle((x-1,lo,x+1,hi),fill="#79869a")

    def advance(self, ticks):
        if not (self.wall or self.switch):
            return super().advance(ticks)
        for _ in range(min(ticks,END-self.tick)):
            old = self.pos[:]
            super().advance(1)
            if self.switch and self.tick == CHANGE:
                self.mapping = self.rotated
            if self.wall:
                x, lo, hi = self.wall
                if abs(self.pos[0]-x) < 6 and lo-4 <= self.pos[1] <= hi+4:
                    if abs(old[0]-x) >= 6:
                        self.pos[0] = x + (6 if old[0] > x else -6)
                        self.vel[0] = 0.
                    else:
                        self.pos[1] = old[1]
                        self.vel[1] = 0.

    def view(self):
        if not (self.wall or self.visual):
            return super().view()
        frame = self.background.copy()
        draw = ImageDraw.Draw(frame)
        if self.target() is not None:
            x,y = map(round,self.target())
            r = self.gr
            draw.ellipse((x-r,y-r,x+r,y+r),fill=self.gcolor)
        x,y = map(round,self.pos)
        r = self.pr
        draw.rectangle((x-r,y-r,x+r,y+r),fill=self.pcolor)
        buf = BytesIO()
        frame.save(buf,"JPEG",quality=85,subsampling=0)
        return buf.getvalue()


class Reference(Controller):
    """E04 with a passive record of which probes showed displacement."""
    def __init__(self):
        super().__init__("E04")
        self.known = {}
        self.events = []

    def decide(self,pos,goal,tick):
        self.observed = pos
        if self.pending is not None and pos is not None:
            k,origin = self.pending
            if max(abs(pos-origin)) >= 3:
                self.known[k] = direction(pos-origin)
        return super().decide(pos,goal,tick)


class Recovery:
    def __init__(self):
        self.since = self.recovered = None

    def record(self, tick, correct):
        if tick < CHANGE or self.recovered is not None:
            return
        if not correct:
            self.since = None
        elif self.since is None:
            self.since = tick
        if self.since is not None and tick - self.since >= 20:
            self.recovered = (self.since - CHANGE)/20


def run_one(trial, capture=None):
    game = Challenge(trial.scene, trial.seed)
    brain = Reference() if trial.version == "E04" else Adaptive(trial.version)
    recovery = Recovery()
    probes = ineffective = false_resets = resets = rollbacks = 0
    times, latencies = [], []
    previous = None
    while game.tick < END:
        t = game.tick
        jpeg = game.view()
        count = len(brain.events)
        start = perf_counter_ns()
        reply = brain.step(jpeg,t)
        times.append((perf_counter_ns()-start)/1e6)
        dt = delay(t, reply.fast, trial.seed)
        latencies.append(dt*50)
        for _,reason,prior in brain.events[count:]:
            if reason == "rollback":
                rollbacks += 1
            else:
                resets += 1
                false_resets += int(prior == game.mapping)
        correct = len(brain.known) == 4 and tuple(brain.mapping) == game.mapping
        recovery.record(t, correct)
        pos = (brain.observed if isinstance(brain,Reference) else
               brain.last_interval[1] if brain.last_interval is not None else None)
        if previous is not None:
            origin, = previous
            ineffective += int(pos is None or origin is None or max(abs(pos-origin)) < 3)
        previous = None
        if game.running.tool == "probe" and game.until > t and t+dt < END:
            previous = (pos,)
            probes += 1
        if capture is not None:
            capture(t,jpeg,brain.phase,reply,dt,game.running.key if game.until > t else "",
                    len(game.hits),brain.events[count:],len(brain.known))
        game.advance(dt)
        if game.tick < END:
            game.install(reply)

    recovery.record(END, len(brain.known)==4 and tuple(brain.mapping)==game.mapping)
    restore_s = recovery.recovered if recovery.recovered is not None else (END-CHANGE)/20
    row = dict(seed=trial.seed, scene=trial.scene, version=trial.version,
               hits=len(game.hits), zero=int(not game.hits),
               wrong=sum(game.mapping[k]!=v for k,v in brain.known.items()),
               unknown=4-len(brain.known),
               effective_wrong=sum(a!=b for a,b in zip(game.mapping,brain.mapping)),
               recovered=int(recovery.recovered is not None) if game.switch else "",
               recovery_s=restore_s if game.switch else "",
               probes=probes, ineffective=ineffective, resets=resets,
               false_resets=false_resets, rollbacks=rollbacks,
               stalls=sum(reason=="stall" for _,reason,_ in brain.events),
               decisions=len(times), simulated_ms=round(mean(latencies),3))
    timing = dict(seed=trial.seed, scene=trial.scene, version=trial.version,
                  step_mean_ms=round(mean(times),5),step_p95_ms=round(float(np.percentile(times,95)),5))
    return row,timing
