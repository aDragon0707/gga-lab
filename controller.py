"""Pixel-only controller for original tracking tasks. No simulator imports."""
from dataclasses import dataclass
from io import BytesIO
from statistics import median

import numpy as np
from PIL import Image

KEYS = ("ArrowRight", "ArrowDown", "ArrowLeft", "ArrowUp")
AXES = ((1, 0), (0, 1), (-1, 0), (0, -1))


@dataclass(frozen=True)
class Reply:
    tool: str = "wait"
    key: str = ""
    ticks: int = 0
    fast: bool = False


@dataclass(frozen=True)
class Options:
    learn: bool = False
    fast: bool = False
    lead: bool = False
    compensate: bool = False


VARIANTS = {
    "B00": Options(),
    "B01": Options(),
    "B02": Options(fast=True),
    "E01": Options(learn=True),
    "E02": Options(True, True),
    "E03": Options(True, True, True),
    "E04": Options(True, True, True, True),
}


def detect(jpeg):
    """Estimate centers from color, with a tolerance for JPEG artifacts."""
    with Image.open(BytesIO(jpeg)) as img:
        r, g, b = np.asarray(img.convert("RGB")).transpose(2, 0, 1)

    def center(mask):
        y, x = np.nonzero(mask)
        if len(x) < 10:
            return None
        return np.array((x.mean(), y.mean()))

    return (center((r < 105) & (g > 160) & (b > 180)),
            center((r > 184) & (g > 148) & (b < 117)))


def direction(delta):
    i = int(abs(delta[1]) > abs(delta[0]))
    return i if delta[i] >= 0 else i + 2


class Controller:
    def __init__(self, version):
        self.opt = VARIANTS[version]
        self.idle = version == "B00"
        self.issued = Reply()
        self.pending = None
        self.mapping = list(range(4))  # key index -> direction index
        self.samples = []
        self.clock = []
        self.probes = 0
        self.prev = None
        self.phase = "start"

    def step(self, jpeg, tick):
        if self.idle:
            self.phase = "idle"
            return Reply()
        pos, goal = detect(jpeg)
        return self.decide(pos, goal, tick)

    def decide(self, pos, goal, tick):
        # The last reply takes effect NOW. Displacement since the previous
        # observation belongs to the earlier command, never this new one.
        active = self.issued
        if self.pending is not None:
            key, origin = self.pending
            if pos is not None:
                delta = pos - origin
                if np.max(np.abs(delta)) >= 3:
                    self.mapping[key] = direction(delta)
                    self.samples.append(float(np.max(np.abs(delta))) / 4)
        self.pending = None
        if active.tool == "probe" and pos is not None:
            self.pending = (KEYS.index(active.key), pos)

        previous = self.prev
        self.prev = (tick, goal)
        if previous and active.fast:
            self.clock = (self.clock + [tick - previous[0]])[-8:]

        if pos is None:
            self.phase, self.issued = "lost", Reply()
        elif self.opt.learn and self.probes < 4:
            self.phase = "probe"
            self.issued = Reply("probe", KEYS[self.probes], 4)
            self.probes += 1
        elif self.pending is not None:
            self.phase, self.issued = "observe", Reply("skip")
        elif goal is None:
            self.phase, self.issued = "idle", Reply(fast=self.opt.fast)
        else:
            self.phase = "track"
            target = goal.copy()
            ahead = float(median(self.clock)) if self.clock else 4.0
            if self.opt.lead and previous and previous[1] is not None:
                dt = tick - previous[0]
                if dt > 0:
                    velocity = (goal - previous[1]) / dt
                    if np.linalg.norm(velocity) < 3:
                        target += (ahead + 2) * velocity
            origin = pos.copy()
            if self.opt.compensate and active.key and self.samples:
                axis = self.mapping[KEYS.index(active.key)]
                origin += np.array(AXES[axis]) * median(self.samples) * min(active.ticks, ahead)
            want = direction(target - origin)
            key = self.mapping.index(want) if want in self.mapping else want
            self.issued = Reply("press", KEYS[key], 8, self.opt.fast)
        return self.issued
