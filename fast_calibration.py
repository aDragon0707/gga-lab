"""E12: fast inertia-safe calibration, corridor escape, and conflict-seeded remap recovery.

Optimized by Gemini 4 Neon on top of E10 (WallTracker vision kept unchanged).
"""
import numpy as np

from controller import AXES, KEYS, Reply, direction
from wall_tracking import E10


class E12(E10):
    """Create one instance per episode. Only step(jpeg, tick) is required."""

    def __init__(self):
        super().__init__()
        self.conflict_obs = {}

    def start_calibration(self, tick, reason, seed_known=None):
        super().start_calibration(tick, reason)
        if seed_known:
            for k, axis in seed_known.items():
                self.confirm(k, axis)
            self.queue = [k for k in range(4) if k not in self.known]
        self.conflict_obs = {}

    def monitor(self, tick, match, key=None, observed=None):
        if match:
            self.conflict_obs = {}
        elif key is not None and observed is not None:
            self.conflict_obs[key] = observed
        super().monitor(tick, match)

    def _measure_probe(self, k, delta, dt, previous):
        decay = min(2.2, dt * 0.46)
        corrected = delta - previous * decay
        major, minor = float(max(abs(corrected))), float(min(abs(corrected)))
        obs = direction(corrected)
        raw_along = float(np.dot(delta, AXES[obs]))
        # Require positive raw displacement along the claimed axis so stopping against a wall
        # or zero-drag deceleration can never fabricate a phantom opposite confirmation.
        if raw_along >= 0.5 and (
            (major >= 3.0 and major >= 1.45 * minor)
            or (major >= 1.5 and major >= 2.2 * minor)
        ):
            if self.confirm(k, obs) and major >= 2.8:
                eff = 2.2 if dt <= 4 else 3.6
                self.samples.append(major / eff)

    def measure(self, tick, pos):
        if self.last_interval is None or pos is None:
            self.last_speed = np.zeros(2)
            return
        t, start, action = self.last_interval
        delta, dt = pos - start, tick - t
        previous = self.last_speed
        self.last_speed = delta / dt
        if not action.key:
            return
        k = KEYS.index(action.key)
        if action.tool == "probe":
            self._measure_probe(k, delta, dt, previous)
            return
        if self.calibrating:
            if self.escape and self.escape[0] == k and float(max(abs(delta))) < 1.5:
                self.escape = [x for x in self.escape if x != k]
            return
        magnitude = float(max(abs(delta)))
        if magnitude < 3:
            self.blocked += 1
            if self.blocked >= 2:
                self.avoid = (self.mapping[k], tick + 16)
                self.blocked = 0
            return
        self.blocked = 0
        corrected = delta - previous * min(1.6, dt * 0.4)
        major, minor = max(abs(corrected)), min(abs(corrected))
        if major < 3 or major < 1.55 * minor:
            return
        observed = direction(corrected)
        if k not in self.known and self.confirm(k, observed):
            return
        self.monitor(tick, self.mapping[k] == observed, k, observed)

    def maybe_recover(self, tick):
        if not self.watch or self.calibrating:
            return
        if tick >= self.cooldown and self.streak >= 2:
            seeded = {}
            used_axes = set()
            for k, ax in self.conflict_obs.items():
                if ax not in used_axes:
                    seeded[k] = ax
                    used_axes.add(ax)
            self.start_calibration(tick, "conflict", seed_known=seeded)

    def calibration_step(self, active, tick, pos):
        if len(self.known) == 4:
            self.queue.clear()
            self.escape.clear()
            self.pending = None
            self.finish_calibration(tick)
            return None
        if self.escape:
            return "escape", Reply("press", KEYS[self.escape.pop(0)], 8, fast=True)
        if len(self.queue) == 1:
            unknown = {k for k in range(len(KEYS)) if k not in self.known}
            if (len(unknown) == 2 and active.tool == "probe"
                    and unknown == {KEYS.index(active.key), self.queue[0]}):
                return "observe", Reply("skip", fast=True)
        if self.queue:
            return "probe", Reply("probe", KEYS[self.queue.pop(0)], 4, fast=True)
        if active.tool == "probe":
            return "observe", Reply("skip", fast=True)
        if len(self.known) < 4 and self.retries < 3:
            self.retries += 1
            unknown = [k for k in range(4) if k not in self.known]
            inward = np.array(self.size) / 2 - pos
            ordered = sorted(self.known, key=lambda k: -np.dot(inward, AXES[self.known[k]]))
            inward_keys = [k for k in ordered if np.dot(inward, AXES[self.known[k]]) > 0]
            if len(inward_keys) == 1:
                self.escape = [inward_keys[0]] * 3
            elif len(inward_keys) >= 2:
                self.escape = inward_keys[:2]
            else:
                self.escape = [unknown[self.retries % len(unknown)]]
            self.queue = unknown
            return "escape", Reply("press", KEYS[self.escape.pop(0)], 8, fast=True)
        self.finish_calibration(tick)
        return None

    def decide(self, pos, goal, tick):
        self.pending = None
        reply = super().decide(pos, goal, tick)
        self.pending = None
        return reply
