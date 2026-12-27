import unittest

from bench.commit_jobs import TASKS
from tuning.projects import PROJECTS
from tuning.repo_rollout import JOBS


class ModuleTests(unittest.TestCase):
    def test_disjoint_from_evaluation_and_previous_training(self):
        self.assertEqual(len({j.key for j in JOBS}), len(JOBS))
        self.assertEqual(len({j.source for j in JOBS}), len(JOBS))
        self.assertFalse({j.source for j in JOBS} & {row[0] for row in TASKS.values()})
        self.assertFalse({j.key for j in JOBS} & {j.key for j in PROJECTS})
        self.assertEqual({j.split for j in JOBS}, {"train", "dev"})

    def test_fixture_contains_only_the_pinned_module(self):
        for job in JOBS:
            files, prompt, grade = job.fixture()
            self.assertEqual(len(files), 1)
            name, text = next(iter(files.items()))
            self.assertIn(name, prompt)
            self.assertNotIn(job.checks, prompt)
            compile(text, name, "exec")
            compile(grade, "checks", "exec")
