import unittest

from bench.long_verify import opportunities, oracle, triggered
from bench.step_profile import Step


class LongVerifyTests(unittest.TestCase):
    def setUp(self):
        self.step = Step(0, 10, 16, 16, 16, 15, 15, 64, 0, 0, 0, 29, 29, 29, 0, 0)

    def test_matching_separate_chains_is_not_one_long_copy(self):
        # Two verified 16-row chains do not establish a single 31-token proposal.
        a = self.step
        b = a._replace(index=1, position=26)
        short = {0: (0, 15, 15, 32), 1: (16, 31, 15, 16)}
        counts, spans = opportunities([a, b], short, 32)
        self.assertEqual(counts["wide"], 2)
        self.assertEqual(counts["long_enough"], 1)
        self.assertEqual(spans, {})
        long = {**short, 0: (0, 31, 31, 32)}
        self.assertEqual(opportunities([a, b], long, 32)[1], {0: 2})
        self.assertEqual(opportunities([a, b], long, 24)[1], {})
        with self.assertRaises(ValueError):
            opportunities([a, b], {**long, 0: (0, 31, 14, 32)}, 32)

    def test_disjoint_merges_and_regressions(self):
        spans = {0: 2, 1: 3, 2: 4}
        self.assertEqual(oracle([30, 40, 40, 30], spans, 38), (64, 2))
        self.assertEqual(oracle([10, 40, 40, 10], spans, 38), (42, 1))
        self.assertEqual(oracle([10, 10, 10, 10], spans, 38), (0, 0))

    def test_charge_failed_decisions_without_knowing_hit_count(self):
        s = self.step
        steps = [s, s, s._replace(length=12)]
        offers = {0: (0, 31, 31, 48), 1: (16, 31, 15, 32), 2: (32, 31, 15, 16)}
        self.assertEqual(triggered(steps, offers, {0: 2}, 0), (2, 1, 87))
        self.assertEqual(triggered(steps, offers, {0: 2}, 24), (1, 1, 58))
        self.assertEqual(triggered(steps, offers, {}, 0), (3, 0, 87))
