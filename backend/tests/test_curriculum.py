import os
import sys
import unittest
from pathlib import Path

_FILE_ROOT = Path(__file__).resolve().parent.parent
BACKEND_ROOT = (
    _FILE_ROOT
    if (_FILE_ROOT / "app" / "projects").exists()
    else Path("/app")
)
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.executor import Executor
from app.core.validator import Validator
from app.services.project_service import ProjectService

NEW_PROJECT_STEPS = {
    "fraud_detection": 10,
    "churn_prediction": 10,
    "mini_gpt": 12,
    "hybrid_rag": 10,
    "llm_guardrails": 10,
    "sql_memory_agent": 10,
    "visual_anomaly": 10,
    "test_time_compute": 12,
    "bitemporal_memory": 10,
}

# Projects already existing before this expansion; smoke-tested without mutating them.
EXISTING_SMOKE_STEPS = [
    ("autonomous_agents", "step01"),
    ("autonomous_agents", "step12"),
]


def _target_projects():
    raw = os.getenv("TEST_PROJECTS", "").strip()
    if raw:
        return [p.strip() for p in raw.split(",") if p.strip()]
    return [p for p in NEW_PROJECT_STEPS if (BACKEND_ROOT / "app" / "projects" / p).exists()]


class TestCurriculumExecution(unittest.TestCase):
    max_step_seconds = float(os.getenv("MAX_STEP_SECONDS", "15.0"))

    @classmethod
    def setUpClass(cls):
        cls.service = ProjectService()
        cls.executor = Executor()
        cls.validator = Validator()

    def test_existing_smoke_projects_still_pass(self):
        if os.getenv("SKIP_EXISTING_SMOKE") == "1":
            self.skipTest("Skipped existing smoke checks via SKIP_EXISTING_SMOKE=1")
        for project, step in EXISTING_SMOKE_STEPS:
            with self.subTest(project=project, step=step):
                scaffold = self.service.scaffold(project, step)
                solution = self.service.solution(project, step)
                exec_res = self.executor.run(scaffold, solution)
                self.assertTrue(
                    exec_res.success,
                    f"{project}/{step} solution execution failed:\n{exec_res.stderr}",
                )
                self.assertEqual(exec_res.stderr, "")
                val_res = self.validator.run(
                    self.service.validator(project, step),
                    exec_res.globals_dict,
                )
                self.assertTrue(
                    val_res.success,
                    f"{project}/{step} solution validation failed: {val_res.message} {val_res.errors}",
                )

    def test_new_projects_solutions_and_starters(self):
        projects = _target_projects()
        self.assertGreater(
            len(projects),
            0,
            f"Expected project folders under {BACKEND_ROOT / 'app' / 'projects'}, found none.",
        )

        for project in projects:
            expected_steps = NEW_PROJECT_STEPS.get(project)
            actual_steps = self.service.list_steps(project)
            if expected_steps is not None:
                self.assertEqual(
                    len(actual_steps),
                    expected_steps,
                    f"{project} expected {expected_steps} steps, found {len(actual_steps)}: {actual_steps}",
                )

            for step in actual_steps:
                scaffold = self.service.scaffold(project, step)
                starter = self.service.starter(project, step)
                solution = self.service.solution(project, step)
                validator_code = self.service.validator(project, step)

                with self.subTest(project=project, step=step, check="scaffold"):
                    self.assertIn("{{USER_CODE}}", scaffold)

                with self.subTest(project=project, step=step, check="starter_fails"):
                    starter_exec = self.executor.run(scaffold, starter)
                    starter_failed = False
                    try:
                        starter_val = self.validator.run(
                            validator_code, starter_exec.globals_dict
                        )
                        starter_failed = not starter_val.success
                    except Exception:
                        starter_failed = True
                    self.assertTrue(
                        starter_failed,
                        f"{project}/{step} starter code unexpectedly passed validation!",
                    )

                with self.subTest(project=project, step=step, check="solution_passes"):
                    sol_exec = self.executor.run(scaffold, solution)
                    self.assertTrue(
                        sol_exec.success,
                        f"{project}/{step} solution raised error:\n{sol_exec.stderr}",
                    )
                    self.assertEqual(
                        sol_exec.stderr,
                        "",
                        f"{project}/{step} produced non-empty stderr:\n{sol_exec.stderr}",
                    )
                    self.assertLess(
                        sol_exec.time_taken,
                        self.max_step_seconds,
                        f"{project}/{step} took {sol_exec.time_taken:.2f}s > {self.max_step_seconds}s",
                    )
                    sol_val = self.validator.run(validator_code, sol_exec.globals_dict)
                    self.assertTrue(
                        sol_val.success,
                        f"{project}/{step} validator rejected reference solution: {sol_val.message} | {sol_val.errors}",
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
