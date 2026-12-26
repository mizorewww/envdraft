import importlib.util
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tuning.projects import PROJECTS


class ProjectTests(unittest.TestCase):
    def test_augmentation_separate_from_live_gate(self):
        from bench.commit_jobs import TASKS
        from tuning.maintenance import PACK

        paths = {path for path, _, _ in PACK}
        self.assertEqual(len(paths), len(PACK))
        self.assertFalse(paths.intersection(path for path, _ in TASKS.values()))
        for path, issue, grade in PACK:
            compile(grade, path, "exec")
            self.assertNotIn(grade, issue)

    def test_split(self):
        self.assertEqual(len(PROJECTS), len({p.key for p in PROJECTS}))
        self.assertEqual(
            [sum(p.split == k for p in PROJECTS) for k in ["train", "dev", "test"]],
            [14, 3, 3],
        )
        for p in PROJECTS:
            for source in (p.code, p.visible, p.hidden):
                compile(source, p.key, "exec")
            self.assertNotIn(p.hidden, p.visible)


class TransportTests(unittest.TestCase):
    def test_postprocessing_deduplicates_cases(self):
        from tuning.finish import inputs

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "inputs.csv"
            p.write_text("case,mode\nB,base\nB,tuned\nA,base\nA,tuned\n")
            self.assertEqual(inputs(p), ["B", "A"])

    def test_wait_only_retries_transient_failure(self):
        import subprocess

        from tuning.finish import wait_for_job

        with (
            patch("tuning.finish.time.sleep"),
            patch(
                "tuning.finish.run",
                side_effect=[
                    subprocess.CalledProcessError(5, "wait"),
                    "",
                    '{"state":"succeeded"}',
                ],
            ) as run,
        ):
            self.assertEqual(wait_for_job("ctl", 12)["state"], "succeeded")
            self.assertEqual(
                [m.args[1] for m in run.call_args_list], ["wait", "wait", "show"]
            )
        with patch(
            "tuning.finish.run", side_effect=subprocess.CalledProcessError(1, "wait")
        ) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                wait_for_job("ctl", 12)
            self.assertEqual(run.call_count, 1)

    def test_repeat_rows_round_trip(self):
        from tuning.portable import shuffle, unique_rows, unshuffle

        raw = np.array(
            [[0, 0x8000, 0xFFFF], [22, 8, 12], [0, 0x8000, 0xFFFF]], np.uint16
        )
        rows, ids = unique_rows(raw, 3)
        self.assertEqual(rows.shape, (2, 3))
        np.testing.assert_array_equal(raw, unshuffle(shuffle(rows), (-1, 3))[ids])

    def test_repeat_analysis_uses_same_inputs(self):
        from tuning.joint_report import compare

        with tempfile.TemporaryDirectory() as td:
            a, b = [Path(td) / f"{label}.csv" for label in "ab"]
            header = (
                "case,rep,mode,valid,prompt,cached,n,count,digest,ms,elapsed,cycles\n"
            )

            def example(case, seq, latency):
                return [
                    f"{case},0,{mode},,10,0,11,11,{seq},{ms},18,2\n"
                    for mode, ms in [("base", latency), ("tuned", 7)]
                ]

            one = example("one", "1", 12)
            other = example("other", "1", 14)
            a.write_text(header + "".join(one + other))
            b.write_text(header + "".join(other + one))
            first, second = compare([a, b])
            self.assertEqual(first, second)
            self.assertEqual(first["unique"]["cases"], 1)
            self.assertEqual(first["matched"]["base_tps"], 833.33)
            b.write_text(header + "".join(other + example("one", "2", 12)))
            with self.assertRaisesRegex(ValueError, "changed across repeats"):
                compare([a, b])


@unittest.skipUnless(importlib.util.find_spec("mlx"), "Apple Silicon training")
class CaptureTests(unittest.TestCase):
    def test_warm_start_validates_adapter_and_base(self):
        import json

        import mlx.core as mx

        from tuning.joint import warm_start

        net = SimpleNamespace(start={"p": mx.zeros((2,))})
        with (
            tempfile.TemporaryDirectory() as d,
            patch("tuning.joint.digest", return_value="base"),
        ):
            path = Path(d) / "w.safetensors"

            def write(cfg, values):
                mx.save_safetensors(
                    str(path),
                    {"p": mx.array(values)},
                    metadata={"state": json.dumps({"config": cfg})},
                )

            cfg = {"base_sha256": "base", "rank": 8}
            write(cfg, [1.0, 2.0])
            start = {"rank": 8}
            self.assertEqual(warm_start(path, net, start)["p"].tolist(), [1, 2])
            self.assertTrue(start["train_dev_only"])
            for prev, values in [
                (cfg | {"smoke": True}, [1.0, 2.0]),
                (cfg | {"base_sha256": "other"}, [1.0, 2.0]),
                (cfg, [float("nan"), 2.0]),
                (cfg, [1.0]),
            ]:
                write(prev, values)
                with self.assertRaises(ValueError):
                    warm_start(path, net, {"rank": 8})

    def test_live_delta_and_anchor(self):
        from tuning.contexts import frames
        from tuning.data import ACT

        with tempfile.TemporaryDirectory() as td:
            source = Path(td)
            act = np.zeros(2, dtype=ACT)
            data = bytearray()
            stream = []
            for i, (off, begin, end) in enumerate([(0, 0, 4), (7, 4, 11)]):
                anchor = 42 + i
                act["header"][i] = [0x45444131, off, anchor, 8]
                data.extend(struct.pack("<5I", 0x45444B31, off, anchor, begin, end))
                data.extend(bytes(8 * 2048 * 2))
                data.extend(bytes((end - begin) * 512 * 5 * 2))
                stream.append(SimpleNamespace(prob=[1], offset=off, tokens=[anchor]))
            (source / "9.kv").write_bytes(data)
            act.tofile(source / "9.act")
            meta = dict(
                serial=9, mode="stock", ahead=0, prompt=1, cached=3, case="example"
            )
            self.assertEqual(
                [
                    (len(delta), end)
                    for _, _, delta, end, _ in frames(source, meta, stream)
                ],
                [(4, 4), (7, 11)],
            )
            for change in [dict(cached=2), dict(ahead=1), dict(mode="tree")]:
                with self.assertRaises(ValueError):
                    list(frames(source, {**meta, **change}, stream))
            stream[0].tokens[0] = 43
            with self.assertRaisesRegex(ValueError, "misaligned"):
                list(frames(source, meta, stream))

    def test_context_window_does_not_leak(self):
        import mlx.core as mx

        from tuning.contexts import States

        data = States.__new__(States)
        data.kv = mx.arange(3010)
        data.arrays = [
            mx.zeros(2),
            mx.array([6, 3007]),
            mx.array([2, 3001]),
            mx.zeros(2),
        ]
        (_, kv, pos), _, _ = data.batch([0, 1])
        self.assertEqual(kv.shape, (2, 2047))
        self.assertEqual(kv[0].min().item(), 4)
        self.assertEqual(kv[0, -1].item(), 5)
        self.assertEqual(kv[1, 0].item(), 960)
        self.assertEqual(kv[1, -1].item(), 3006)
        self.assertEqual(pos[:, 0].tolist(), [2, 3001])

    def test_block_mixed_tasks_before_staging(self):
        from tuning.contexts import States, sources

        records = [
            (dict(case=str(i), task="a", draft=0, split=split), [])
            for i, split in enumerate(["train", "test"])
        ]
        with patch("tuning.contexts.records", return_value=records):
            with self.assertRaisesRegex(ValueError, "multiple splits"):
                States(Path("x"), train_dev_only=True)
            with self.assertRaisesRegex(ValueError, "augmentation"):
                list(sources(Path("a"), Path("b")))

    def test_filter_dev(self):
        from tuning.stage import subset

        d = SimpleNamespace(
            split=dict(train=[0], dev=[1, 2, 3], test=[]),
            meta=[
                dict(digest="seen"),
                dict(phase="post_tool", digest="seen"),
                dict(phase="initial", digest="new"),
                dict(phase="post_tool", digest="other"),
            ],
        )
        t, v = subset(d)
        self.assertEqual((t, v.tolist()), ([0], [3]))
        d.split["test"] = [4]
        with self.assertRaises(ValueError):
            subset(d)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch")
    def test_quantization_and_causal_conv(self):
        import mlx.core as mx
        import torch

        from tuning import cuda_fit, stack
        from tuning.data import quantize

        rng = np.random.default_rng(100)
        x = rng.normal(size=(2, 8, 2048)).astype("f")
        dynamic = rng.normal(size=(2, 8, 512)).astype("f")
        taps = rng.normal(size=(2, 2, 2048)).astype("f")
        a = stack.conv(*map(mx.array, [x, dynamic, taps]), 0)
        b = cuda_fit.conv(*map(torch.from_numpy, [x, dynamic, taps]), 0)
        np.testing.assert_allclose(
            np.asarray(a.astype(mx.float32)), b.float().numpy(), atol=0.04, rtol=0.01
        )
        changed = x.copy()
        changed[:, 4:] += 1
        other = cuda_fit.conv(*map(torch.from_numpy, [changed, dynamic, taps]), 0)
        self.assertTrue(torch.equal(other[:, :4], b[:, :4]))
        mat = x.reshape(-1, 2048)
        q = np.asarray(quantize(mx.array(mat))).astype("f")
        u = cuda_fit.repack(torch.from_numpy(mat)).float().numpy()
        self.assertLess(abs(q - u).mean(), 0.01)
