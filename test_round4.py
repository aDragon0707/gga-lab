import unittest
from io import BytesIO
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

import challenge
from challenge import Challenge, Trial
from tracking import ShapeTracker
from trial4 import SEEDS, frozen_reference, run_one, summarize, tasks
from wall_tracking import E10, WallTracker, supported_foreground


class WallTrackerTests(unittest.TestCase):
    def test_old_wall_misses(self):
        for seed in (3011, 3014, 3016, 3023, 3024, 3026, 3030, 3040, 3047):
            with self.subTest(seed=seed):
                game = Challenge("combined", seed)
                frame = game.view()
                self.assertIsNone(ShapeTracker().detect(frame)[0])
                tracker = WallTracker()
                pos, goal = tracker.detect(frame)
                self.assertTrue(tracker.retried)
                np.testing.assert_allclose(pos, game.pos, atol=1)
                np.testing.assert_allclose(goal, game.target(), atol=1)
                np.testing.assert_array_equal(tracker.motion, [0, 0])

    def test_no_retry_after_success(self):
        tracker = WallTracker()
        tracker.detect(Challenge("combined", 3011).view())
        frame = Challenge("mixed", 4000).view()
        with patch("wall_tracking.supported_foreground", side_effect=AssertionError):
            result = tracker.detect(frame)
        self.assertFalse(tracker.retried)
        for actual, expected in zip(result, ShapeTracker().detect(frame)):
            np.testing.assert_array_equal(actual, expected)

    def test_neutral_wall_and_diagonal_speckle(self):
        rgb = np.zeros((6, 6, 3), dtype=np.uint8)
        rgb[1:5, 1:5] = (190, 40, 190)
        rgb[0, 0] = (200, 0, 0)
        rgb[1:5, 5] = (219, 224, 235)
        # An isolated border pixel must not wrap around.
        rgb[0, 5] = (200, 0, 0)
        np.testing.assert_array_equal(supported_foreground(rgb), np.pad(np.ones((4, 4)), 1))

    def test_no_player_after_a_recovery(self):
        tracker = WallTracker()
        tracker.detect(Challenge("combined", 3011).view())
        frame = Image.new("RGB", (64, 48), "#191919")
        ImageDraw.Draw(frame).ellipse((10, 10, 22, 22), fill="#00dd88")
        buf = BytesIO()
        frame.save(buf, "JPEG", quality=85, subsampling=0)
        self.assertEqual(tracker.detect(buf.getvalue()), (None, None))
        self.assertTrue(tracker.retried)
        self.assertIsNone(tracker.player)

    def test_ambiguous_fallback_abstains(self):
        mask = np.zeros((30, 30), dtype=bool)
        mask[3:12, 3:12] = True
        mask[17:26, 17:26] = True
        with patch("wall_tracking.supported_foreground", return_value=mask):
            self.assertEqual(WallTracker().detect(Challenge("combined", 3011).view()),
                             (None, None))

    def test_frame_only_interface(self):
        agent = E10()
        reply = agent.step(Challenge("combined", 3011).view(), 0)
        self.assertEqual(reply.tool, "probe")


class TrialTests(unittest.TestCase):
    def test_replay_agrees_with_e08_in_every_scene(self):
        for scene in challenge.SCENES:
            job = Trial(scene, 4001, "E08")
            baseline, _ = challenge.run_one(job)
            current, _ = run_one(job)
            for key in ("hits", "zero", "recovered", "recovery_s", "decisions", "simulated_ms"):
                self.assertEqual(current[key], baseline[key], (scene, key))
            self.assertEqual(current["retries"], 0)

    def test_lost_time_counts_simulated_seconds(self):
        old, _ = run_one(Trial("combined", 3011, "E08"))
        new, _ = run_one(Trial("combined", 3011, "E10"))
        self.assertEqual((old["first_ok"], old["lost_s"], old["wrong_s"]), (0, 30, 0))
        self.assertEqual((new["first_ok"], new["hits"], new["mistakes"]), (1, 3, 0))
        self.assertLess(new["lost_s"], old["lost_s"])

    def test_pairs_and_guards(self):
        seeds = set()
        for split, total in (("dev", 384), ("holdout", 1536)):
            self.assertEqual(len(set(tasks(split))), total)
            self.assertTrue(seeds.isdisjoint(SEEDS[split]))
            seeds.update(SEEDS[split])
        for previous in challenge.SEEDS.values():
            self.assertTrue(seeds.isdisjoint(previous))
        with self.assertRaisesRegex(ValueError, "requires --freeze"):
            frozen_reference("holdout", None)
        with self.assertRaisesRegex(ValueError, "missing or duplicate"):
            summarize([dict(scene="wall", seed=4000, version="E08")] * 384, [], "dev")
        with self.assertRaises(KeyError):
            run_one(Trial("combined", 4000, "E11"))


if __name__ == "__main__":
    unittest.main()
