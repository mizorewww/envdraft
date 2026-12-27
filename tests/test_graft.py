import unittest

from bench.graft import SuffixIndex, hits


class MatchTests(unittest.TestCase):
    def test_prompt_proposal_retains_spine_and_stops_at_document_boundary(self):
        history = (2, 3)
        matcher = SuffixIndex([(1, 2, 3, 4, 5, 6), (7, 8)], 3)
        self.assertEqual(list(matcher.propose(history, (4,))), [(3, (4, 5, 6))])
        self.assertEqual(list(matcher.propose(history, (4, 5, 6))), [])

    def test_generated_context_grows_only_with_commit(self):
        matcher = SuffixIndex([], 3)
        first = (3, 4, 5)
        matcher.append(first, 0)
        self.assertEqual(list(matcher.propose((3, 4), (5,))), [])
        next_history = first + (6, 7, 8, 3, 4)
        matcher.append(next_history, len(first))
        self.assertEqual(
            list(matcher.propose(next_history, (5,))), [(3, (5, 6, 7, 8, 3, 4))]
        )
        final = next_history + (5, 6, 9, 3, 4)
        matcher.append(final, len(next_history))
        matches = list(matcher.propose(final, (5,)))
        self.assertEqual(matches[0], (3, (5, 6, 9, 3, 4)))
        self.assertEqual(matches[1][1], (5, 6, 7, 8, 3, 4, 5, 6, 9, 3, 4))

    def test_stop_tokens_and_mismatches_end_hits(self):
        self.assertEqual(hits((1, 2, 3), (1, 4, 3)), 1)
        self.assertEqual(hits((1, 248046, 2), (1, 248046, 2)), 1)
        self.assertEqual(hits((1, 2, 3), (1, 2)), 2)

    def test_candidate_never_exceeds_target_budget(self):
        matcher = SuffixIndex([range(100)], 3)
        self.assertEqual(
            next(iter(matcher.propose((0, 1), (2, 3)))), (4, tuple(range(2, 17)))
        )
