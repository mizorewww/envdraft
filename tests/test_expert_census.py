import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from bench.expert_census import census, ideal_read_ms


class CensusTest(unittest.TestCase):
    def test_ignore_summary(self):
        with TemporaryDirectory() as temp:
            report = Path(temp) / "profile"
            row = "40 visits of 16 rows, 8 a row: 42.00 (12.00/22.00/5.75/2.25/0.00)"
            report.write_text("B1 routed experts: " + row + "\n  " + row + "\n")
            a = census(report, 16)
            self.assertEqual(len(a), 1)
            self.assertAlmostEqual(ideal_read_ms(a), 0.3981312)
            with self.assertRaises(ValueError):
                census(report, 8)
            report.write_text(row.replace("42.00", "41.00"))
            with self.assertRaises(ValueError):
                census(report, 16)
