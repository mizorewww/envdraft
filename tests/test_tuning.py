import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import duckdb
import numpy as np

from tuning.capture import cases
from tuning.compare import schedule


class RequestTests(unittest.TestCase):
    def test_whole_request_retention_summary(self):
        from tuning.report import estimate

        rows = [
            dict(
                base=b,
                tuned=t,
                native=b,
                states=10,
                tree_mismatches=0,
                baseline_mismatches=0,
                gained=1,
                lost=0,
            )
            for b, t in [(20, 22), (30, 33)]
        ]
        result = estimate(rows, 100)
        self.assertEqual(result["won"], 2)
        self.assertEqual(result["change_pct"], 10)
        self.assertEqual(result["interval_pct"], [10, 10])

    def test_no_target_answers_or_recorded_turns(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "data.parquet"
            db = duckdb.connect()
            db.execute(
                "create table items (domain varchar, prompt varchar, answer varchar)"
            )
            db.executemany(
                "insert into items values ('terminal_code', ?, 'secret')",
                [(v * 350,) for v in "abcdeafg"],
            )
            db.execute("copy items to ? (format parquet)", [str(p)])
            db.close()
            pi = dict(
                messages=[
                    dict(role="system", content="Pi"),
                    dict(role="user", content="private turn"),
                ],
                tools=["bash"],
            )
            with patch("tuning.capture.prompt", return_value=pi):
                a = cases(p, 0, 3, "tool")
                b = cases(p, 3, 3, "tool")
            self.assertEqual(len(a), 3)
            self.assertEqual(sum("tools" in r for r in a.values()), 2)
            self.assertNotIn("private turn", str(a))
            self.assertNotIn("secret", str(a))
            self.assertEqual(
                len({v["messages"][-1]["content"] for v in [*a.values(), *b.values()]}),
                6,
            )

    def test_live_reverses_draft_order(self):
        from tuning.live import schedule as plan

        self.assertEqual(
            plan("A", ["B", "C"], "r"),
            [
                ("A", ["r1"]),
                ("B", ["r2"]),
                ("C", ["r3", "r4"]),
                ("B", ["r5"]),
                ("A", ["r6"]),
            ],
        )
        self.assertEqual(
            plan("A", ["B"], "r"), [("A", ["r1"]), ("B", ["r2", "r3"]), ("A", ["r4"])]
        )

    def test_balanced_serial_order(self):
        sched = schedule(list(range(12)))
        for k in ["base", "tuned"]:
            self.assertEqual(
                sorted(key for tag, part in sched if tag == k for key in part),
                list(range(12)),
            )
        self.assertEqual(sched[1][1], sched[0][1][::-1] + sched[2][1][::-1])


@unittest.skipUnless(importlib.util.find_spec("mlx"), "optional Apple Silicon training")
class TuningTests(unittest.TestCase):
    def test_rotating_split_breaks_correlation_with_tool_template(self):
        from tuning.data import validation

        def dev(split):
            return [i for i in range(126) if validation(f"of{i:04d}-input", split)]

        self.assertEqual(dev("legacy"), list(range(0, 126, 9)))
        chosen = dev("rotating")
        self.assertEqual([i // 9 for i in chosen], list(range(14)))
        self.assertEqual(sum(i % 3 == 1 for i in chosen), 5)

    def test_first_miss_ends_path_even_when_later_candidate_matches(self):
        from tuning.data import example

        step = SimpleNamespace(
            tokens=[333], future=[1, 500, 33], candidates=np.arange(112).reshape(7, 16)
        )
        y, valid, prev, idx, path = example(step)
        self.assertEqual(y.tolist(), [1, 500, 33, 0, 0, 0, 0])
        self.assertEqual(valid.sum(), 3)
        self.assertEqual(prev[:3].tolist(), [333, 1, 500])
        self.assertEqual(idx[2], 1)
        self.assertEqual(path.tolist(), [True] + [False] * 6)

    def test_capture_checks_activation_alignment(self):
        from tuning.data import ACT, checked

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            arr = np.zeros(1, dtype=ACT)
            step = SimpleNamespace(
                offset=2,
                tokens=[42],
                future=[18],
                forced=False,
                prob=[1],
                labels=lambda: None,
            )
            meta = dict(serial=91, mode="stock", cached=0, ahead=0)
            arr["header"] = [0x45444131, 2, 42, 8]
            arr.tofile(src / "91.act")
            self.assertEqual(len(list(checked(src, meta, [step]))), 1)
            step.offset = 3
            with self.assertRaisesRegex(ValueError, "wrong step"):
                list(checked(src, meta, [step]))
            with self.assertRaisesRegex(ValueError, "without lookahead"):
                list(checked(src, dict(meta, ahead=1), [step]))

    def test_both_taps(self):
        import mlx.core as mx

        from tuning.data import residual

        projected = mx.broadcast_to(
            mx.arange(8, dtype=mx.float32)[None, :, None], (1, 8, 2048)
        )
        taps = mx.stack([mx.full((2048,), 2.0), mx.full((2048,), 3.0)])
        v = residual(projected, mx.zeros((1, 8, 512)), taps)
        np.testing.assert_equal(np.asarray(v[0, :, 1]), 2 + 5 * np.arange(7))

    def test_expected_prefix_stops_and_discounts(self):
        import mlx.core as mx

        from tuning.fit import prefix_reward

        path = mx.array([[True, True, False], [True, True, True]])
        loss = mx.full((2, 3), float(np.log(2)))
        np.testing.assert_allclose(np.asarray(prefix_reward(loss, path)), [0.75, 0.875])

    def test_tree_requires_correct_ancestors(self):
        from tuning.prefix import keep

        ids = np.tile(np.arange(7 * 16).reshape(1, 7, 16), (2, 1, 1))
        prob = np.zeros((2, 7, 16, 16), np.float32)
        prob[..., 0] = 1
        gold = ids[..., 0].copy()
        gold[1, 2] = -1
        self.assertEqual(keep(ids, prob, gold).tolist(), [8, 3])

    def test_export_refuses_to_replace_a_draft(self):
        from tuning.export import export

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileExistsError):
                export(None, Path(tmp))
