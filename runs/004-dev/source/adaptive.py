"""Pixel-only round-three controllers. A reply begins at the next observation."""
from itertools import permutations

import numpy as np

from controller import AXES, KEYS, Controller, Options, Reply, detect, direction
from tracking import ShapeTracker


def complete(known, prior):
    """Complete a one-to-one map provisionally, preserving prior choices."""
    candidates = (p for p in permutations(range(4))
                  if all(p[k] == d for k, d in known.items()))
    return list(max(candidates, key=lambda p: sum(a == b for a,b in zip(p,prior))))


class Adaptive(Controller):
    def __init__(self, version):
        super().__init__("E04")
        self.opt = Options(False, True, True, True)
        self.watch = version in ("E07", "E08", "E09")
        self.rescue = version == "E09"
        self.vision = ShapeTracker() if version in ("E08", "E09") else None
        self.known = {}
        self.queue = list(range(4))
        self.calibrating = True
        self.retries = 0
        self.last_interval = None
        self.last_speed = np.zeros(2)
        self.events = []
        self.verified = None
        self.backup = None
        self.streak = self.blocked = 0
        self.cooldown = self.last_progress = 0
        self.last_conflict = -1000
        self.previous_distance = None
        self.avoid = None
        self.escape = []
        self.trial = None
        self.matches = 0

    def confirm(self, key, axis):
        if axis in self.known.values() and self.known.get(key) != axis:
            return False
        self.known[key] = axis
        self.mapping = complete(self.known, self.mapping)
        if len(self.known) == 3:
            self.known = dict(enumerate(self.mapping))
        return True

    def start_calibration(self, tick, reason):
        self.events.append((tick, reason, tuple(self.mapping)))
        self.backup = self.verified if self.rescue else None
        self.trial = None
        self.known.clear()
        self.samples = []
        self.queue = list(range(4))
        self.escape.clear()
        self.retries = self.streak = self.matches = self.blocked = 0
        self.calibrating = True
        self.last_conflict = -1000
        self.last_progress = tick
        self.avoid = None

    def rollback(self, tick):
        mapping, samples = self.backup
        self.events.append((tick, "rollback", tuple(self.mapping)))
        self.mapping, self.samples = list(mapping), list(samples)
        self.known = dict(enumerate(mapping))
        self.backup = self.trial = None
        self.cooldown = tick + 40
        self.streak = self.matches = self.blocked = 0
        self.last_progress = tick
        self.last_conflict = -1000

    def finish_calibration(self, tick):
        self.calibrating = False
        self.cooldown = tick + 40
        self.streak = self.blocked = 0
        self.last_conflict = -1000
        self.matches = 0
        if self.backup is not None:
            if len(self.known) != 4:
                self.rollback(tick)
            else:
                self.trial = tick

    def monitor(self, tick, match):
        if match:
            self.streak = 0
            self.matches += 1
            if self.rescue and self.matches >= 3 and len(self.known) == 4 and self.samples:
                self.verified = (tuple(self.mapping), tuple(self.samples))
                self.trial = self.backup = None
        else:
            self.matches = 0
            self.streak += 1
            self.last_conflict = tick

    def maybe_recover(self, tick):
        if not self.watch or self.calibrating:
            return
        if self.trial is not None and (self.streak >= 3 or tick-self.trial >= 100):
            self.rollback(tick)
        elif tick >= self.cooldown:
            if self.streak >= 3:
                self.start_calibration(tick, "conflict")
            elif self.rescue and tick-self.last_progress >= 100 and tick-self.last_conflict <= 40:
                self.start_calibration(tick, "stall")

    def measure(self, tick, pos):
        if self.last_interval is None or pos is None:
            self.last_speed = np.zeros(2)
            return
        t, start, action = self.last_interval
        delta, dt = pos-start, tick-t
        previous = self.last_speed
        self.last_speed = delta/dt
        if not action.key:
            return
        k = KEYS.index(action.key)
        magnitude = float(max(abs(delta)))
        if action.tool == "probe":
            if magnitude >= 3 and self.confirm(k, direction(delta)):
                self.samples.append(magnitude/4)
            return
        if self.calibrating:
            return
        if magnitude < 3:
            self.blocked += 1
            if self.blocked >= 2:
                self.avoid = (self.mapping[k], tick + 16)
                self.blocked = 0
            return
        self.blocked = 0
        # Reject nearly diagonal movement and short coasting intervals.
        corrected = delta - previous * min(1.6, dt*.4)
        major, minor = max(abs(corrected)), min(abs(corrected))
        if major < 3 or major < 1.55*minor:
            return
        observed = direction(corrected)
        if k not in self.known and self.confirm(k, observed):
            return
        self.monitor(tick, self.mapping[k] == observed)

    def calibration_step(self, active, tick, pos):
        if self.escape:
            return "escape", Reply("press", KEYS[self.escape.pop(0)], 8)
        if self.queue:
            return "probe", Reply("probe", KEYS[self.queue.pop(0)], 4)
        if active.tool == "probe":
            return "observe", Reply("skip")
        if len(self.known) < 4 and self.retries < 2:
            # After a blocked probe, move along confirmed axes into free space
            # before re-testing only the unresolved keys.
            self.retries += 1
            unknown = [k for k in range(4) if k not in self.known]
            inward = np.array(self.size)/2 - pos
            ordered = sorted(self.known, key=lambda k: -np.dot(inward, AXES[self.known[k]]))
            self.escape = [k for k in ordered if np.dot(inward, AXES[self.known[k]]) > 0][:2]
            if not self.escape:
                self.escape = ordered[:1] or [unknown[self.retries % len(unknown)]]
            self.queue = unknown
            return "escape", Reply("press", KEYS[self.escape.pop(0)], 8)
        self.finish_calibration(tick)
        return None

    def step(self, jpeg, tick):
        if not hasattr(self, "size"):
            from io import BytesIO
            from PIL import Image
            with Image.open(BytesIO(jpeg)) as im:
                self.size = im.size
        pos, goal = self.vision.detect(jpeg) if self.vision else detect(jpeg)
        active = self.issued
        self.measure(tick, pos)
        self.last_interval = (tick, pos, active) if pos is not None else None
        if pos is None:
            self.previous_distance = None
            self.phase, self.issued = "lost", Reply()
            self.prev = (tick, None)
            return self.issued
        if goal is None and self.previous_distance is not None and self.previous_distance <= 28:
            self.last_progress = tick
            self.last_conflict = -1000
        self.previous_distance = None if goal is None else float(np.linalg.norm(pos-goal))
        self.maybe_recover(tick)
        if self.calibrating:
            result = self.calibration_step(active, tick, pos)
            if result:
                self.phase, self.issued = result
                self.prev = (tick, goal)
                return self.issued
        answer = super().decide(pos, goal, tick)
        if self.avoid and tick < self.avoid[1] and answer.key and goal is not None:
            axis = self.avoid[0]
            if self.mapping[KEYS.index(answer.key)] == axis:
                alt = (axis+1) % 4
                if np.dot(goal-pos, AXES[alt]) < 0:
                    alt = (alt+2) % 4
                self.phase = "escape"
                self.issued = Reply("press", KEYS[self.mapping.index(alt)], 8, True)
        return self.issued
