import unittest

from bench.commit_jobs import TASKS
from tuning.projects import PROJECTS
from tuning.repo_rollout import JOBS


class ModuleTests(unittest.TestCase):
    def test_library_copy_cannot_shadow_standard_modules(self):
        from tuning.library_rollout import JOBS as library

        self.assertEqual(len({j.key for j in library}), 10)
        self.assertEqual(len({j.module for j in library}), 10)
        self.assertFalse(
            {j.key for j in library} & {j.key for j in JOBS + list(PROJECTS)}
        )
        self.assertEqual(sum(j.split == "train" for j in library), 8)
        for job in library:
            files, prompt, checks = job.fixture()
            self.assertEqual(list(files), [f"work_{job.module}.py"])
            self.assertNotIn(job.checks, prompt)
            name, code = next(iter(files.items()))
            compile(code, name, "exec")
            compile(checks, "checks", "exec")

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
