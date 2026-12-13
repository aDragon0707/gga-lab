import unittest
from unittest.mock import Mock

import numpy as np

import challenge
import trial4
from arena import Arena, Case, END, delay
from challenge import Challenge, Trial
from controller import KEYS, Reply
from fast_calibration import E12
from trial5 import SEEDS, frozen_reference, run_one, summarize, tasks


def feed(bot, frames, goal=(160.0, 60.0)):
    bot.size = (176, 120)
    g = np.array(goal, dtype=float)
    bot.vision.detect = Mock(side_effect=[
        (np.array((x, y), dtype=float), g) for _, x, y in frames
    ])
    return [bot.step(b"", tick) for tick, _, _ in frames]


class FastCalibrationTests(unittest.TestCase):
    def test_defers_fourth_probe_and_exits_immediately(self):
        bot = E12()
        replies = feed(bot, [
            (0, 60, 60),
            (4, 60, 60),
            (8, 60, 66),
            (12, 54, 66),
        ])
        self.assertEqual(replies, [
            Reply("probe", KEYS[0], 4, True),
            Reply("probe", KEYS[1], 4, True),
            Reply("probe", KEYS[2], 4, True),
            Reply("skip", "", 0, True),
        ])
        self.assertEqual(bot.known, {0: 1, 1: 2})
        self.assertEqual(bot.queue, [3])

        nxt = feed(bot, [(16, 54, 60)])[0]
        self.assertEqual(bot.mapping, [1, 2, 3, 0])
        self.assertEqual(len(bot.known), 4)
        self.assertFalse(bot.calibrating)
        self.assertIsNone(bot.pending)
        self.assertEqual(nxt, Reply("press", KEYS[3], 8, True))

    def test_blocked_third_probe_falls_back_to_fourth(self):
        bot = E12()
        feed(bot, [(0, 60, 60), (4, 60, 60), (8, 60, 66), (12, 54, 66)])
        rep = feed(bot, [(16, 54, 66)])[0]
        self.assertEqual(rep, Reply("probe", KEYS[3], 4, True))
        self.assertTrue(bot.calibrating)

    def test_coasting_and_zero_motion_do_not_falsely_confirm(self):
        bot = E12()
        bot.last_speed = np.array([2.58, 0.0])
        bot.last_interval = (328, np.array([154.0, 6.0]), Reply("probe", KEYS[0], 4, True))
        bot.measure(336, np.array([160.2, 6.0]))
        self.assertEqual(bot.known, {})

        bot2 = E12()
        bot2.last_speed = np.array([2.5, 0.0])
        bot2.last_interval = (4, np.array([60.0, 60.0]), Reply("probe", KEYS[1], 4, True))
        bot2.measure(8, np.array([60.0, 60.0]))
        self.assertEqual(bot2.known, {})

        bot3 = E12()
        bot3.last_speed = np.array([2.58, 0.0])
        bot3.last_interval = (4, np.array([168.0, 60.0]), Reply("probe", KEYS[1], 4, True))
        bot3.measure(8, np.array([170.0, 60.0]))
        self.assertEqual(bot3.known, {})

    def test_clean_small_border_velocity_probe_confirms(self):
        bot = E12()
        bot.last_speed = np.zeros(2)
        bot.last_interval = (8, np.array([6.0, 114.0]), Reply("probe", KEYS[1], 4, True))
        bot.measure(12, np.array([6.0, 112.3]))
        self.assertEqual(bot.known, {1: 3})
        self.assertEqual(bot.samples, [])

    def test_collinear_two_key_corridor_escapes_inward(self):
        bot = E12()
        bot.size = (176, 120)
        bot.known = {0: 1, 3: 3}
        bot.queue = []
        bot.escape = []
        phase, rep = bot.calibration_step(Reply("skip"), 24, np.array([170.0, 6.0]))
        self.assertEqual(phase, "escape")
        self.assertEqual(rep, Reply("press", KEYS[0], 8, True))
        self.assertEqual(bot.escape, [0, 0])
        self.assertEqual(bot.queue, [1, 2])

    def test_no_outward_corridor_push_when_only_outward_known(self):
        bot = E12()
        bot.size = (176, 120)
        bot.known = {0: 1}
        bot.queue = []
        bot.escape = []
        phase, rep = bot.calibration_step(Reply("skip"), 56, np.array([6.0, 96.0]))
        self.assertEqual(phase, "escape")
        self.assertNotEqual(rep.key, KEYS[0])
        self.assertEqual(bot.escape, [])

    def test_two_conflicts_seed_new_mapping(self):
        bot = E12()
        bot.known = {0: 0, 1: 1, 2: 2, 3: 3}
        bot.mapping = [0, 1, 2, 3]
        bot.finish_calibration(0)
        bot.monitor(44, False, key=1, observed=2)
        bot.maybe_recover(44)
        self.assertFalse(bot.calibrating)
        bot.monitor(48, False, key=1, observed=2)
        bot.maybe_recover(48)
        self.assertTrue(bot.calibrating)
        self.assertEqual(bot.known, {1: 2})
        self.assertEqual(bot.queue, [0, 2, 3])
        self.assertEqual(bot.events[-1][1], "conflict")

    def test_zero_drag_and_high_drag_calibration(self):
        for drag in (0.0, 0.78):
            g = Arena(Case("mixed", 105, True))
            g.drag = drag
            b = E12()
            while g.tick < 120:
                t = g.tick
                rep = b.step(g.view(), t)
                dt = delay(t, rep.fast, 105)
                g.advance(dt)
                if g.tick < END:
                    g.install(rep)
            self.assertEqual(tuple(b.mapping), g.mapping)

    def test_frame_only_interface(self):
        agent = E12()
        reply = agent.step(Challenge("combined", 3011).view(), 0)
        self.assertEqual(reply.tool, "probe")
        self.assertTrue(reply.fast)


class Trial5Tests(unittest.TestCase):
    def test_replay_agrees_with_trial4_on_e10(self):
        for scene in challenge.SCENES:
            job = Trial(scene, 8000, "E10")
            ref, _ = trial4.run_one(job)
            cur, _ = run_one(job)
            for key in ref:
                self.assertEqual(cur[key], ref[key], (scene, key))

    def test_pairs_and_guards(self):
        seeds = set()
        for split, total in (("dev", 384), ("holdout", 1536)):
            self.assertEqual(len(set(tasks(split))), total)
            self.assertTrue(seeds.isdisjoint(SEEDS[split]))
            seeds.update(SEEDS[split])
        for previous in list(challenge.SEEDS.values()) + list(trial4.SEEDS.values()):
            self.assertTrue(seeds.isdisjoint(previous))
        with self.assertRaisesRegex(ValueError, "requires --freeze"):
            frozen_reference("holdout", None)
        with self.assertRaisesRegex(ValueError, "missing or duplicate"):
            summarize([dict(scene="wall", seed=8000, version="E10")] * 384, [], "dev")
        with self.assertRaises(KeyError):
            run_one(Trial("combined", 8000, "E13"))


if __name__ == "__main__":
    unittest.main()
