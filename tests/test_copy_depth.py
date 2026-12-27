import unittest

from bench.copy_depth import candidates, plan
from bench.graft import SuffixIndex


class CopyDepthTests(unittest.TestCase):
    def test_proposal_bound_and_no_uncommitted_prefix(self):
        seq = tuple(range(60))
        index = SuffixIndex([seq], 3)
        self.assertEqual(next(iter(index.propose(seq[:3], ())))[1], seq[3:18])
        self.assertEqual(next(iter(index.propose(seq[:3], (), limit=31)))[1], seq[3:34])
        self.assertEqual(candidates([], seq), [1] * len(seq))
        self.assertEqual(candidates([seq], seq)[2], 32)
        self.assertEqual(candidates([seq], seq[:5] + (90,))[2], 3)
        with self.assertRaises(ValueError):
            list(index.propose(seq[:3], (1, 2), limit=1))

    def test_partial_history_cannot_read_a_later_copy(self):
        seq = (1, 2, 3, 4, 5, 6) * 3
        lengths = candidates([], seq)
        self.assertEqual(lengths[2], 1)
        self.assertEqual(lengths[8], 7)
        self.assertEqual(lengths[-1], 1)

    def test_skip_a_local_match_and_never_double_count(self):
        lengths = [4, 6, 5, 4, 3, 2, 1]
        result = plan(lengths, {4: 3, 6: 3.5})
        self.assertEqual(result["net"], 2.5)
        self.assertEqual(result["calls6"], 1)
        self.assertEqual(result["kept6"], 6)
        self.assertEqual(plan(lengths, {4: 4})["net"], 0.0)
