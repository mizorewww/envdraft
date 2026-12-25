import unittest

from bench.phases import phase_rows


class Phases(unittest.TestCase):
    def test_compaction(self):
        turn = {
            "type": "message_end",
            "message": {"role": "assistant", "usage": {"output": 12}},
        }
        comp = {"type": "compaction_end", "result": {"usage": {"output": 12}}}
        req = {
            "timings": {
                "predicted_n": 12,
                "prompt_n": 40,
                "cache_n": 4,
                "predicted_ms": 110,
                "prompt_ms": 81,
            }
        }
        self.assertEqual(
            phase_rows([turn, comp, turn], [req] * 3),
            {
                k: [1, 12, 40, 4, 110, 81]
                for k in ("ordinary", "summary", "after_summary")
            },
        )
        with self.assertRaises(ValueError):
            phase_rows([turn, comp, turn], [req, req])
        with self.assertRaises(ValueError):
            phase_rows([turn], [{"timings": {"predicted_n": 13}}])
