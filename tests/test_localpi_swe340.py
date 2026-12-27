import json
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path

from bench.swe300_live import experiment_options
from router.localpi import swe340


class PiProfileTests(unittest.TestCase):
    def test_local_profile_matches_live_experiment(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            tree = Path("runtime").resolve()
            env = {
                "ENVDRAFT_SPLASH32": str(tree),
                "ENVDRAFT_MODE": "swe340",
                "ENVDRAFT_WORKDIR": "/work",
                "ENVDRAFT_BRIDGE32": "0",
                "ENVDRAFT_REACH": "40",
                "SPLASH": "stock",
            }
            with self.assertRaisesRegex(SystemExit, "v19"):
                swe340(env)
            draft = Path(".local/stack-v19/draft")
            draft.mkdir(parents=True)
            (draft / "config.json").touch()
            (draft / "model.safetensors").touch()
            build = tree / "build"
            build.mkdir(parents=True)
            (build / "splash").touch(mode=0o755)
            (build / "splash.metallib").touch()
            stamp = build / "chain32.json"
            stamp.write_text("{}")
            with self.assertRaisesRegex(SystemExit, "v131"):
                swe340(env)
            stamp.write_text(
                json.dumps({"metal/kernels/common/gguf_staged_tile.h": "mock"})
            )
            self.assertEqual(swe340(env), "toolwide")
            self.assertEqual(env.pop("SPLASH"), str(tree))
            self.assertEqual(env.pop("ENVDRAFT_SPLASH32"), str(tree))
            self.assertEqual(env.pop("ENVDRAFT_DRAFT"), str(draft.resolve()))
            self.assertEqual(env.pop("ENVDRAFT_WORKDIR"), "/work")
            self.assertEqual(env.pop("ENVDRAFT_MODE"), "swe340")
            self.assertEqual(
                env,
                experiment_options(
                    "toolwide",
                    [
                        "register-input",
                        "route-scores",
                        "gate",
                        "direct16",
                        "history",
                        "confirmed",
                        "lean-stage",
                    ],
                    refresh=128,
                    chain32=64,
                ),
            )
