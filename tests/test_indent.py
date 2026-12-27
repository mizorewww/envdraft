import unittest

from bench.indent import coverage, variations


class IndentTests(unittest.TestCase):
    def test_json_then_raw_and_escaped_offsets(self):
        variants = list(variations('f:\n    return "x"\n'))
        self.assertIn((1, r"f:\n    return \"x\"\n"), variants)
        self.assertIn((2, 'f:\nreturn "x"\n'), variants)
        self.assertIn((3, r"f:\n        return \"x\"\n"), variants)
        self.assertIn((3, r"f:\nreturn \"x\"\n"), variants)
        self.assertEqual(list(variations("a")), [(0, "a")])

    def test_successors_are_from_past_only_and_views_accumulate(self):
        banks = [[], [[1, 2, 3, 4]], [], [[1, 2, 3, 4, 5, 6]]]
        result = coverage(banks, (1, 2, 3, 4, 5, 6))
        self.assertEqual([v[2] for v in result], [1, 2, 2, 4])
        self.assertEqual(result[0], [1] * 6)
        self.assertEqual(coverage([[]], (1, 2, 3, 4, 1, 2, 3, 4))[0][6], 2)
