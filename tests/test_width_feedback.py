import unittest

from bench.width_feedback import Feedback, compare


class FeedbackTests(unittest.TestCase):
    def test_full_future_required(self):
        state = Feedback()
        for i in range(6):
            self.assertFalse(state.decide(i, 3, False))
            state.record(3, False, 6)
        self.assertFalse(state.decide(19, 3, False))
        self.assertTrue(state.decide(20, 3, False))
        self.assertFalse(state.decide(21, 9, False))
        with self.assertRaises(ValueError):
            state.decide(21, 3, False)

    def test_reset_and_censor(self):
        rows = [
            {
                "rows": 8,
                "generated": 16 * i,
                "length": 3,
                "prior": 0,
                "censored": int(i == 0),
                "lookup": 16,
                "retained": 8,
            }
            for i in range(8)
        ]
        result = compare([rows, rows])
        self.assertEqual(result["shared_changed"], 2)
        self.assertEqual(result["censored"], 2)
        self.assertAlmostEqual(result["shared_delta"], 10.56)
