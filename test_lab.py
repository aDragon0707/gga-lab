import unittest
import numpy as np

from arena import Arena, Case, END, cases, play, delay
from controller import Controller, Reply, detect, KEYS


class Timing(unittest.TestCase):
    def setUp(self):
        self.game = Arena(Case("static", 100, False))

    def test_boundary(self):
        old = self.game.pos[:]
        self.game.advance(8)
        self.game.install(Reply("press", KEYS[0], 8))
        self.assertEqual(old, self.game.pos)
        self.game.advance(4)
        self.assertAlmostEqual(self.game.pos[0], old[0]+4*self.game.speed)
        self.game.install(Reply("skip"))
        self.game.advance(12)
        self.assertAlmostEqual(self.game.pos[0], old[0]+8*self.game.speed)

    def test_wait_interrupts(self):
        self.game.install(Reply("press", KEYS[1], 8))
        self.game.advance(4)
        old = self.game.pos[:]
        self.game.install(Reply())
        self.game.advance(8)
        self.assertEqual(old, self.game.pos)
        self.assertEqual(self.game.interruptions, 1)

    def test_clock(self):
        for t in range(0, END, 4):
            quick, slow = [delay(t, mode, 100) for mode in (True, False)]
            self.assertIn(quick, (4, 8))
            self.assertEqual(slow - quick, 4)

    def test_hit_limit(self):
        self.game.goals = [tuple(self.game.pos)] * END
        self.game.advance(END+1)
        self.assertEqual(self.game.hits, list(range(6)))
        self.assertEqual(self.game.first, 0)
        self.assertEqual(self.game.tick, END)


class Policy(unittest.TestCase):
    def test_perception(self):
        game = Arena(Case("static", 100, False))
        p, q = detect(game.view())
        np.testing.assert_allclose(p, game.pos, atol=1)
        np.testing.assert_allclose(q, game.target(), atol=1)
        game.hits.append(0)
        self.assertIsNone(detect(game.view())[1])

    def test_lagged_credit(self):
        c = Controller("E01")
        pos = np.array([22., 22.])
        self.assertEqual(c.decide(pos, None, 0).key, KEYS[0])
        self.assertEqual(c.decide(pos, None, 8).key, KEYS[1])
        self.assertEqual(c.samples, [])
        c.decide(pos + [0, 8], None, 16)
        self.assertEqual(c.mapping[0], 1)
        self.assertEqual(c.samples, [2.0])

    def test_fast_after_calibration(self):
        c = Controller("E02")
        a = Arena(Case("static", 101, True))
        for i in range(6):
            reply = c.step(a.view(), a.tick)
            self.assertEqual(reply.fast, i == 5)
            a.advance(8)
            a.install(reply)
        self.assertEqual(tuple(c.mapping), a.mapping)

    def test_lost_position(self):
        self.assertEqual(Controller("E02").decide(None, np.ones(2), 0).tool, "wait")

    def test_repeatable(self):
        case = Case("moving", 107, True)
        self.assertEqual(play(case, "E02"), play(case, "E02"))

    def test_holdout_split(self):
        train = list(cases("dev"))
        test = list(cases("holdout"))
        self.assertEqual((len(train), len(test)), (72, 48))
        self.assertFalse({c.seed for c in train} & {c.seed for c in test})
        self.assertEqual(sum(c.changed for c in test), 24)
        self.assertFalse({Arena(c).mapping for c in train if c.changed} &
                         {Arena(c).mapping for c in test if c.changed})


if __name__ == "__main__":
    unittest.main()
