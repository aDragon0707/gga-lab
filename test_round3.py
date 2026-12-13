import unittest
from itertools import permutations

import numpy as np

from adaptive import Adaptive, complete
from arena import Case, play
from challenge import Challenge, Recovery, Trial, run_one
from controller import KEYS, Reply, detect
from tracking import ShapeTracker, components
from trial3 import tasks, compare, metrics


class ChallengeTests(unittest.TestCase):
    def test_fixed_pairs(self):
        dev, hold = tasks("dev"), tasks("holdout")
        self.assertEqual((len(set(dev)),len(set(hold))), (720,1440))
        self.assertFalse({c.seed for c in dev} & {c.seed for c in hold})
        plain, mixed = Challenge("mixed",2001), Challenge("combined",2001)
        self.assertEqual(plain.goals, mixed.goals)
        self.assertEqual((plain.speed,plain.mapping),(mixed.speed,mixed.mapping))

    def test_original_unchanged(self):
        for seed in (2000,2003):
            old = play(Case("mixed",seed,bool(seed%2)), "E04")
            new, timing = run_one(Trial("mixed",seed,"E04"))
            self.assertEqual((old["hits"],old["decisions"],old["wrong_axes"]),
                             (new["hits"],new["decisions"],new["effective_wrong"]))
            self.assertGreater(timing["step_mean_ms"],0)

    def test_wall_is_solid_but_finite(self):
        a = Challenge("wall",2000)
        x = a.pos[0]
        key = KEYS[0 if a.wall[0]>x else 2]
        a.install(Reply("press",key,8))
        a.advance(8)
        self.assertEqual(a.pos[0],x)
        a.install(Reply("press",KEYS[1],40))
        a.advance(40)
        a.install(Reply("press",key,8))
        a.advance(8)
        self.assertNotEqual(a.pos[0],x)

    def test_switch_while_pressing(self):
        a = Challenge("switch",2000)
        a.advance(296)
        old = a.mapping
        a.install(Reply("press",KEYS[0],8))
        a.advance(3)
        self.assertEqual(a.mapping,old)
        a.advance(1)
        self.assertTrue(all(x!=y for x,y in zip(a.mapping,old)))
        a.advance(4)
        self.assertNotEqual(a.pos[1],60)

    def test_recovery_needs_stability(self):
        r = Recovery()
        for t,ok in [(292,True),(300,True),(316,False),(320,True),(336,True)]:
            r.record(t,ok)
        self.assertIsNone(r.recovered)
        r.record(340,True)
        self.assertEqual(r.recovered,1)
        row,_ = run_one(Trial("switch",2001,"E04"))
        self.assertEqual((row["recovered"],row["recovery_s"]),(0,15))


class AdaptiveTests(unittest.TestCase):
    def test_one_to_one(self):
        for axes in permutations(range(4)):
            known = dict(enumerate(axes[:3]))
            self.assertEqual(tuple(complete(known,[0,1,2,3])),axes)
        c = Adaptive("E06")
        self.assertTrue(c.confirm(0,1))
        self.assertFalse(c.confirm(1,1))
        self.assertEqual(c.known,{0:1})

    def test_blocked_probe_keeps_unknown(self):
        c = Adaptive("E06")
        c.last_interval = (0,np.zeros(2),Reply("probe",KEYS[0],4))
        c.measure(8,np.ones(2))
        self.assertFalse(c.known)
        self.assertEqual(c.samples,[])
        c.measure(8,np.array([0,8]))
        self.assertEqual(c.known,{0:1})

    def test_three_conflicts_and_cooldown(self):
        c = Adaptive("E07")
        c.finish_calibration(0)
        for t in (8,16,24):
            c.monitor(t,False)
            c.maybe_recover(t)
        self.assertFalse(c.events)
        c.monitor(40,True)
        for t in (44,48):
            c.monitor(t,False)
            c.maybe_recover(t)
        self.assertFalse(c.events)
        c.monitor(52,False)
        c.maybe_recover(52)
        self.assertEqual(c.events[0][1],"conflict")
        self.assertTrue(c.calibrating)

    def test_stall_needs_conflict_and_restores_backup(self):
        c = Adaptive("E09")
        c.known = dict(enumerate(c.mapping))
        c.samples = [2.]
        c.finish_calibration(0)
        for t in (10,20,30):
            c.monitor(t,True)
        c.maybe_recover(100)
        self.assertFalse(c.events)
        c.monitor(104,False)
        c.maybe_recover(104)
        self.assertEqual(c.events[-1][1],"stall")
        c.mapping = [1,2,3,0]
        c.finish_calibration(152)
        self.assertEqual(c.events[-1][1],"rollback")
        self.assertEqual(c.mapping,[0,1,2,3])
        self.assertEqual(c.samples,[2.])

    def test_loss_does_not_fabricate_motion(self):
        c = Adaptive("E08")
        c.step(Challenge("mixed",2001).view(),0)
        a = Challenge("vision",2001)
        a.pcolor = a.gcolor = "#202020"
        reply = c.step(a.view(),8)
        self.assertEqual(reply.tool,"wait")
        self.assertIsNone(c.last_interval)

    def test_connected_runs_merge(self):
        mask = np.zeros((12,12),bool)
        mask[2:10,2:10] = True
        mask[2:6,5:7] = False
        entries = list(components(mask))
        self.assertEqual(len(entries),1)
        np.testing.assert_allclose(entries[0][0],[5.5,5.5])
        self.assertAlmostEqual(entries[0][1],56/64)

    def test_visual_shapes(self):
        for seed in range(2000,2024):
            a = Challenge("vision",seed)
            a.goals[0] = (28,30)
            pos, goal = ShapeTracker().detect(a.view())
            np.testing.assert_allclose(pos,a.pos,atol=1)
            np.testing.assert_allclose(goal,(28,30),atol=1)

    def test_legacy_centroids_on_familiar_pair(self):
        game = Challenge("mixed",2000)
        game.goals[0] = (28,30)
        jpeg = game.view()
        tracker = ShapeTracker()
        for got, expected in zip(tracker.detect(jpeg),detect(jpeg)):
            np.testing.assert_array_equal(got,expected)
        game.hits.append(0)
        self.assertIsNone(tracker.detect(game.view())[1])

    def test_switch_to_unfamiliar_palette(self):
        tracker = ShapeTracker()
        tracker.detect(Challenge("mixed",2000).view())
        game = Challenge("vision",2002)
        game.goals[0] = (135,102)
        pos,goal = tracker.detect(game.view())
        np.testing.assert_allclose(pos,game.pos,atol=1)
        np.testing.assert_allclose(goal,(135,102),atol=1)

    def test_paired_statistics_and_duplicates(self):
        values = {"a":{"mixed":np.zeros(3),"corner":np.ones(3),"wall":np.zeros(3)},
                  "b":{"mixed":np.zeros(3),"corner":np.zeros(3),"wall":np.zeros(3)}}
        diff,lo,hi,_,ok = compare(values,"a","b",("corner","wall"))
        np.testing.assert_allclose(diff,50)
        self.assertEqual((lo,hi,ok),(50,50,True))
        with self.assertRaises(ValueError):
            metrics([],"dev")


if __name__=="__main__":
    unittest.main()
