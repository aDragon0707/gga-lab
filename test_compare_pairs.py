import csv
import tempfile
import unittest
from pathlib import Path

from compare_pairs import compare_episodes


class ComparePairsTest(unittest.TestCase):
    def compare(self, rows, **kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episodes.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["scene", "seed", "version", "hits", *[f"w{n}" for n in range(1, 7)]])
                writer.writerows(rows)
            return compare_episodes([path], "base", "candidate", bootstrap=128, **kwargs)

    @staticmethod
    def rows():
        return [
            [scene, seed, policy, hits, *([1] * hits + [0] * (6 - hits))]
            for scene in ("mixed", "combined")
            for seed in (10001, 10002)
            for policy, hits in (("base", 0), ("candidate", 1))
        ]

    def test_seed_block_summary(self):
        result = self.compare(self.rows())
        self.assertEqual((result["seed_count"], result["episode_pairs"]), (2, 4))
        self.assertAlmostEqual(result["overall"]["delta_pp"], 100 / 6)
        self.assertEqual(result["overall"]["wins"], 4)
        self.assertEqual(result["overall"]["paired_95pct_interval_pp"], [100 / 6] * 2)

    def test_refuses_incomplete_or_duplicate_pairs(self):
        rows = self.rows()
        for invalid in (rows[:-1], rows[:-2], rows + rows[:1]):
            with self.subTest(size=len(invalid)), self.assertRaises(ValueError):
                self.compare(invalid)

    def test_refuses_invalid_hits(self):
        rows = self.rows()
        rows[0][3] = 3
        with self.assertRaisesRegex(ValueError, "inconsistent hit counts"):
            self.compare(rows)

    def test_archive_must_be_opted_in(self):
        rows = self.rows()
        for row in rows:
            row[1] -= 1000
        with self.assertRaisesRegex(ValueError, "not a new evaluation seed"):
            self.compare(rows)
        self.assertEqual(self.compare(rows, allow_historical=True)["episode_pairs"], 4)

    def test_declared_scope_detects_a_seed_missing_from_both_versions(self):
        rows = self.rows()
        self.assertEqual(self.compare(rows)["grid_scope"], "observed grid only")
        with self.assertRaisesRegex(ValueError, "declared seed/scene grid"):
            self.compare(rows, expected_seeds=range(10001, 10004),
                         expected_scenes=("mixed", "combined"))
        self.assertEqual(self.compare(rows, expected_seeds=range(10001, 10003),
                                      expected_scenes=("mixed", "combined"))["grid_scope"],
                         "declared grid")
